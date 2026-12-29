"""Unit tests for Track 3 synthetic reasoning & grokking datasets and trainer."""

from __future__ import annotations

from pathlib import Path

import yaml

from data.synthetic_tasks import ModularAdditionDataset, StateTrackingDataset
from training.train_synthetic import run_synthetic_training


def test_modular_addition_disjoint_and_exact():
    tr = ModularAdditionDataset(p=17, train_frac=0.4, split="train", seed=7)
    va = ModularAdditionDataset(p=17, train_frac=0.4, split="val", seed=7)
    assert len(tr) + len(va) == 17 * 17
    tr_set = {(int(x[0]), int(x[2])) for x in tr.inputs}
    va_set = {(int(x[0]), int(x[2])) for x in va.inputs}
    assert tr_set.isdisjoint(va_set)
    for x, y in zip(tr.inputs, tr.targets):
        assert (int(x[0]) + int(x[2])) % 17 == int(y)


def test_state_tracking_symbolic_semantics():
    ds = StateTrackingDataset(n_samples=200, n_vars=4, n_vals=16, n_ops=6, seed=123)
    v = ds.vocab
    assert ds.inputs.shape == (200, 4 * 4 + 6 * 4 + 2)
    for seq, target in zip(ds.inputs, ds.targets):
        s = seq.tolist()
        state = [0] * 4
        # Replay all 4+6 ops
        for i in range(0, len(s) - 2, 4):
            op, a, b, sep = s[i : i + 4]
            assert sep == v.OP_SEP
            if op == v.OP_SET:
                state[a - v.n_vals] = b
            elif op == v.OP_SWAP:
                u, w = a - v.n_vals, b - v.n_vals
                state[u], state[w] = state[w], state[u]
            elif op == v.OP_INC:
                u = a - v.n_vals
                state[u] = (state[u] + 1) % v.n_vals
        assert s[-2] == v.OP_QUERY
        q = s[-1] - v.n_vals
        assert state[q] == int(target)


def test_synthetic_trainer_smoke(tmp_path: Path):
    cfg = yaml.safe_load(Path("configs/track3_grokking_mod97.yaml").read_text())
    cfg["task"]["p"] = 17
    cfg["model"]["d_model"] = 32
    cfg["model"]["d_ff"] = 64
    cfg["training"]["eval_every"] = 2
    cfg["training"]["save_steps"] = [4]
    cfg["training"]["checkpoints_dir"] = str(tmp_path / "ckpts")
    cfg["training"]["results_dir"] = str(tmp_path / "res")
    rec = run_synthetic_training(cfg, max_steps_override=4)
    assert rec["step"] == 4
    assert "fourier_top5_frac" in rec
    assert (tmp_path / "ckpts" / "step_000004.safetensors").exists()
    assert (tmp_path / "res" / "metrics.jsonl").exists()
