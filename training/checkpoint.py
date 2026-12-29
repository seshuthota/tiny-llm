"""Checkpointing: weights-only safetensors milestones, full resumable states, and HF Hub sync."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from model.transformer import TinyLM


def _unwrap_model(model: torch.nn.Module) -> TinyLM:
    # Handle torch.compile OptimizedModule wrapper
    if hasattr(model, "_orig_mod"):
        return model._orig_mod  # type: ignore[return-value]
    return model  # type: ignore[return-value]


def save_developmental_checkpoint(
    model: torch.nn.Module,
    output_dir: str | Path,
    tokens_seen: int,
    step: int,
    extra_meta: Optional[dict[str, Any]] = None,
    hf_repo_id: str = "",
) -> Path:
    raw = _unwrap_model(model)
    ckpt_dir = Path(output_dir) / "developmental"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tag = f"tokens_{tokens_seen:010d}"
    weights_path = ckpt_dir / f"{tag}.safetensors"
    meta_path = ckpt_dir / f"{tag}.json"

    # Drop duplicate tied lm_head.weight for safetensors compatibility
    state = {
        k: v.detach().cpu().contiguous()
        for k, v in raw.state_dict().items()
        if not (raw.config.tie_embeddings and k == "lm_head.weight")
    }
    save_file(state, str(weights_path))

    meta = {
        "step": step,
        "tokens_seen": tokens_seen,
        "model_config": raw.config.__dict__,
        **(extra_meta or {}),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    if hf_repo_id:
        _upload_to_hf(weights_path, hf_repo_id, f"developmental/{weights_path.name}")
        _upload_to_hf(meta_path, hf_repo_id, f"developmental/{meta_path.name}")

    return weights_path


def load_developmental_checkpoint(model: TinyLM, weights_path: str | Path) -> TinyLM:
    state = load_file(str(weights_path), device="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if model.config.tie_embeddings:
        model.lm_head.weight = model.tok_emb.weight
        missing = [k for k in missing if k != "lm_head.weight"]
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch: missing={missing}, unexpected={unexpected}")
    return model


def save_resume_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    output_dir: str | Path,
    step: int,
    tokens_seen: int,
    config: dict[str, Any],
    keep_last: int = 2,
    hf_repo_id: str = "",
) -> Path:
    raw = _unwrap_model(model)
    ckpt_dir = Path(output_dir) / "resume"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    path = ckpt_dir / f"step_{step:07d}.pt"
    tmp_path = ckpt_dir / f"step_{step:07d}.pt.tmp"
    payload = {
        "step": step,
        "tokens_seen": tokens_seen,
        "model_state": raw.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "config": config,
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)

    # Prune old resume checkpoints
    existing = sorted(ckpt_dir.glob("step_*.pt"))
    for old in existing[:-keep_last]:
        old.unlink(missing_ok=True)

    if hf_repo_id:
        _upload_to_hf(path, hf_repo_id, f"resume/{path.name}")

    return path


def find_latest_resume_checkpoint(output_dir: str | Path) -> Optional[Path]:
    ckpt_dir = Path(output_dir) / "resume"
    if not ckpt_dir.exists():
        return None
    existing = sorted(ckpt_dir.glob("step_*.pt"))
    return existing[-1] if existing else None


def load_resume_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    path: str | Path,
) -> tuple[int, int]:
    raw = _unwrap_model(model)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    raw.load_state_dict(payload["model_state"])
    if raw.config.tie_embeddings:
        raw.lm_head.weight = raw.tok_emb.weight
    optimizer.load_state_dict(payload["optimizer_state"])
    torch.set_rng_state(payload["torch_rng"])
    np.random.set_state(payload["numpy_rng"])
    return int(payload["step"]), int(payload["tokens_seen"])


def _upload_to_hf(local_path: Path, repo_id: str, path_in_repo: str) -> None:
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="model",
        )
    except Exception as exc:
        print(f"[WARN] HF Hub upload failed for {local_path.name}: {exc}")
