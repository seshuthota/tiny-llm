"""End-to-end unit test for scripts/eval_track2.py using a tiny RoPE+SwiGLU model."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.config import ModelConfig
from model.transformer import TinyLM
from scripts.eval_track2 import evaluate_track2, run_natural_text_induction_probe


def test_eval_track2_end_to_end(tmp_path: Path) -> None:
    cfg_dict = {
        "model": {
            "vocab_size": 256,
            "n_layer": 2,
            "d_model": 32,
            "n_head": 4,
            "d_ff": 64,
            "seq_len": 128,
            "dropout": 0.0,
            "tie_embeddings": True,
            "eos_token_id": 0,
            "norm_type": "rmsnorm",
            "pos_emb_type": "rope",
            "mlp_type": "swiglu",
            "use_bias": False,
        }
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_dict))

    run_dir = tmp_path / "run"
    dev_dir = run_dir / "checkpoints_25m" / "developmental"
    dev_dir.mkdir(parents=True)

    cfg = ModelConfig.from_dict(cfg_dict["model"])
    for r, tok_count in [(0, 0), (5, 32_768_000)]:
        torch.manual_seed(r + 1)
        m = TinyLM(cfg)
        sd = {k: v.contiguous() for k, v in m.state_dict().items() if k != "lm_head.weight"}
        save_file(sd, str(dev_dir / f"round_{r:04d}_tokens_{tok_count:010d}.safetensors"))

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rng = np.random.default_rng(123)
    for fname in ("val_cosmopedia.bin", "val_fineweb.bin", "val_python.bin"):
        tokens = rng.integers(10, 256, size=1024, dtype=np.uint16)
        tokens.tofile(data_dir / fname)

    out_dir = tmp_path / "out"
    report = evaluate_track2(
        run_dir=run_dir,
        cfg_path=cfg_path,
        data_dir=data_dir,
        out_dir=out_dir,
        device_arg="cpu",
        val_batches=2,
        batch_size=2,
    )

    assert len(report["developmental"]) == 2
    assert report["developmental"][0]["round_id"] == 0
    assert report["developmental"][1]["round_id"] == 5
    for dom in ("cosmopedia", "fineweb", "python"):
        assert dom in report["developmental"][1]["domains"]
        assert report["developmental"][1]["domains"][dom]["loss"] > 0.0

    for row in report["developmental"]:
        nat = row["natural_induction"]
        assert set(nat) == {"cosmopedia", "fineweb", "python"}
        for dom_res in nat.values():
            # seg_len is capped at (seq_len - 1) // 2 so [EOS] seg seg fits in the context
            assert dom_res["seg_len"] == 63
            assert dom_res["n_segments"] == 128
            for key in ("loss_repeat", "loss_bag", "loss_fresh", "max_induction", "order_gain", "copy_gain"):
                assert key in dom_res
            assert abs(dom_res["order_gain"] - (dom_res["loss_bag"] - dom_res["loss_repeat"])) < 1e-3
            assert abs(dom_res["copy_gain"] - (dom_res["loss_fresh"] - dom_res["loss_repeat"])) < 1e-3
            assert 0.0 <= dom_res["max_induction"] <= 1.0

    mod = report["code_vs_prose_modularity"]
    assert mod is not None
    assert len(mod["per_layer_mlp"]) == 2
    assert len(mod["top_python_neurons"]) == 10
    assert len(mod["attn_entropy_diff_code_minus_prose"]) == 2

    assert (out_dir / "track2_eval.json").exists()
    parsed = json.loads((out_dir / "track2_eval.json").read_text())
    assert parsed["num_parameters"] == report["num_parameters"]
    for fig in (
        "track2_domain_scaling.png",
        "track2_induction_phase_transition.png",
        "track2_code_vs_prose_modularity.png",
        "track2_natural_text_induction.png",
    ):
        assert (out_dir / "figures" / fig).exists()


def test_natural_probe_rewards_an_order_aware_copier() -> None:
    """A model that predicts the token after the previous occurrence must show a large order_gain;
    shuffling the first copy breaks that, while an untrained model shows ~0 order_gain."""
    cfg = ModelConfig.from_dict({
        "vocab_size": 64, "n_layer": 1, "d_model": 16, "n_head": 2, "d_ff": 32, "seq_len": 128,
        "dropout": 0.0, "tie_embeddings": True, "eos_token_id": 0, "norm_type": "rmsnorm",
        "pos_emb_type": "rope", "mlp_type": "swiglu", "use_bias": False,
    })
    torch.manual_seed(0)
    model = TinyLM(cfg).eval()
    g = torch.Generator().manual_seed(1)
    # distinct tokens within each segment so "token after previous occurrence" is unambiguous
    segs = torch.stack([torch.randperm(63, generator=g)[:40] + 1 for _ in range(16)])
    untrained = run_natural_text_induction_probe(model, segs, torch.device("cpu"))
    assert abs(untrained["order_gain"]) < 0.5

    class Copier(torch.nn.Module):
        """Oracle induction: logits peak on the token that followed the previous occurrence of the current token."""
        def __init__(self, base):
            super().__init__()
            self.config = base.config
            self.base = base
        def forward(self, x, cache=None, **kw):
            logits, _ = self.base(x, cache=cache)
            out = torch.zeros_like(logits)
            for b in range(x.size(0)):
                for t in range(x.size(1)):
                    prev = (x[b, :t] == x[b, t]).nonzero()
                    if len(prev):
                        out[b, t, x[b, int(prev[-1]) + 1]] = 20.0
            return out, None

    oracle = run_natural_text_induction_probe(Copier(model), segs, torch.device("cpu"))
    assert oracle["acc_repeat"] > 0.95
    assert oracle["order_gain"] > 5.0
