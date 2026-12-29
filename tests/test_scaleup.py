import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
import yaml

from distributed.diloco_coordinator import DiLoCoState, make_handler
from distributed.diloco_worker import _worker_rank
from model.config import ModelConfig
from model.transformer import TinyLM


def test_modern_arch_sdpa_cache_parity_and_doc_mask() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=256,
        n_layer=2,
        d_model=64,
        n_head=4,
        d_ff=176,
        seq_len=32,
        norm_type="rmsnorm",
        pos_emb_type="rope",
        mlp_type="swiglu",
        use_bias=False,
    )
    model = TinyLM(cfg)
    model.eval()
    assert model.pos_emb is None

    x = torch.randint(1, 256, (2, 16))
    x[0, 6] = 0  # EOS boundary
    logits_fast, _ = model(x, doc_masking=True)
    cache: dict[str, torch.Tensor] = {}
    logits_cached, _ = model(x, doc_masking=True, cache=cache)
    assert torch.allclose(logits_fast, logits_cached, atol=1e-5)
    assert "attn_pattern.0" in cache and "mlp_post.1" in cache

    # Modifying story 1 (before EOS at pos 6) must NOT affect logits in story 2 (pos 7..15)
    x_mod = x.clone()
    x_mod[0, 1:5] = torch.randint(1, 256, (4,))
    logits_mod, _ = model(x_mod, doc_masking=True)
    assert torch.allclose(logits_fast[0, 7:], logits_mod[0, 7:], atol=1e-5)


def test_all_configs_param_counts() -> None:
    expected_ranges = {
        "configs/tinylm_3m.yaml": (2_500_000, 5_500_000),
        "configs/tinylm_9m.yaml": (8_000_000, 9_500_000),
        "configs/tinylm_9m_modern.yaml": (8_000_000, 9_500_000),
        "configs/tinylm_18m.yaml": (14_000_000, 19_500_000),
        "configs/tinylm_18m_modern.yaml": (14_000_000, 19_500_000),
        "configs/tinylm_50m_modern.yaml": (44_000_000, 56_000_000),
    }
    for path, (lo, hi) in expected_ranges.items():
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        m = TinyLM(ModelConfig.from_dict(cfg["model"]))
        n = m.num_parameters()
        assert lo <= n <= hi, f"{path}: {n:,} not in [{lo:,}, {hi:,}]"


def test_diloco_two_workers_end_to_end(tmp_path: Path) -> None:
    # Build two tiny synthetic shards
    for i in range(2):
        arr = np.memmap(tmp_path / f"shard_{i}.bin", dtype=np.uint16, mode="w+", shape=(4096,))
        arr[:] = np.random.default_rng(42 + i).integers(1, 128, size=4096, dtype=np.uint16)
        arr.flush()

    cfg = {
        "experiment": {"name": "diloco-test", "seed": 42},
        "model": {
            "vocab_size": 128,
            "n_layer": 2,
            "d_model": 32,
            "n_head": 4,
            "d_ff": 88,
            "seq_len": 16,
            "norm_type": "rmsnorm",
            "pos_emb_type": "rope",
            "mlp_type": "swiglu",
            "use_bias": False,
        },
        "data": {"doc_masking": True},
        "diloco": {
            "num_workers": 2,
            "inner_steps": 2,
            "outer_lr": 0.7,
            "outer_momentum": 0.9,
            "total_outer_rounds": 2,
        },
        "training": {
            "tokens_per_update": 64,
            "micro_batch_size": 4,
            "lr": 1e-3,
            "min_lr": 1e-4,
            "warmup_steps": 1,
            "weight_decay": 0.1,
            "beta1": 0.9,
            "beta2": 0.95,
            "grad_clip": 1.0,
            "checkpoints_dir": str(tmp_path / "ckpts"),
            "results_dir": str(tmp_path / "results"),
        },
    }

    state = DiLoCoState(
        config=cfg,
        min_workers=2,
        outer_lr=0.7,
        outer_momentum=0.9,
        total_rounds=2,
        save_every_rounds=1,
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state, auth_token="secret123"))
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        url = f"http://127.0.0.1:{port}"
        threads = [
            threading.Thread(
                target=_worker_rank,
                args=(0, 1, 1, cfg, f"w{i}", str(tmp_path / f"shard_{i}.bin"), url, "secret123", 2, 29570 + i),
            )
            for i in range(2)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
            assert not t.is_alive()
    finally:
        server.shutdown()

    st = state.get_status()
    assert st["done"] is True
    assert st["round_id"] == 2
    assert st["total_tokens"] == 2 * 2 * 2 * 64  # 2 rounds * 2 workers * 2 steps * 64 tok
    assert (tmp_path / "ckpts" / "coordinator_state.pt").exists()
    metrics = [json.loads(line) for line in (tmp_path / "results" / "diloco_metrics.jsonl").read_text().splitlines()]
    assert len(metrics) == 2
