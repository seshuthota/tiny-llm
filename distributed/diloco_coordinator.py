"""Fault-tolerant HTTP DiLoCo Coordinator (Outer Nesterov Momentum + Checkpointing).

Runs on a single small Maritime VM (or local machine) and coordinates K worker VMs.
Each worker performs H local AdamW steps, submits pseudo-gradient delta (theta_global - theta_local)
as safetensors bytes, and pulls the updated global weights once min_workers have reported.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch
import yaml
from safetensors.torch import load as load_safetensors_bytes
from safetensors.torch import save as save_safetensors_bytes
from safetensors.torch import save_file

from model.config import ModelConfig
from model.transformer import TinyLM
from training.logger import JSONLLogger


class DiLoCoState:
    def __init__(
        self,
        config: dict[str, Any],
        min_workers: int,
        outer_lr: float,
        outer_momentum: float,
        total_rounds: int,
        save_every_rounds: int = 5,
    ) -> None:
        self.lock = threading.Lock()
        self.config = config
        self.min_workers = min_workers
        self.outer_lr = outer_lr
        self.outer_momentum = outer_momentum
        self.total_rounds = total_rounds
        self.save_every_rounds = save_every_rounds

        model_cfg = ModelConfig.from_dict(config["model"])
        torch.manual_seed(int(config["experiment"]["seed"]))
        model = TinyLM(model_cfg)
        print(
            f"[Coordinator] Initialized TinyLM: {model.num_parameters():,} params "
            f"({model.num_parameters(non_embedding=True):,} non-emb)",
            flush=True,
        )

        # Deduplicate tied weights when serializing
        self.param_names = [n for n, _ in model.named_parameters()]
        self.weights: dict[str, torch.Tensor] = {
            n: p.detach().cpu().float().clone() for n, p in model.named_parameters()
        }
        self.velocity: dict[str, torch.Tensor] = {
            n: torch.zeros_like(t) for n, t in self.weights.items()
        }

        self.round_id = 0
        self.total_tokens = 0
        self.pending_deltas: dict[str, dict[str, torch.Tensor]] = {}
        self.pending_meta: dict[str, dict[str, Any]] = {}
        self.cached_weights_bytes: bytes = save_safetensors_bytes(self.weights)

        train_cfg = config["training"]
        self.ckpt_dir = Path(train_cfg["checkpoints_dir"])
        self.dev_dir = self.ckpt_dir / "developmental"
        self.dev_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir = Path(train_cfg["results_dir"])
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.logger = JSONLLogger(self.results_dir / "diloco_metrics.jsonl")

        self._resume_if_exists()
        if self.round_id == 0:
            self._save_developmental_ckpt(avg_loss=None)

    def _coord_state_path(self) -> Path:
        return self.ckpt_dir / "coordinator_state.pt"

    def _resume_if_exists(self) -> None:
        p = self._coord_state_path()
        if not p.exists():
            return
        state = torch.load(p, map_location="cpu", weights_only=False)
        self.round_id = int(state["round_id"])
        self.total_tokens = int(state["total_tokens"])
        self.weights = {k: v.float().cpu() for k, v in state["weights"].items()}
        self.velocity = {k: v.float().cpu() for k, v in state["velocity"].items()}
        self.cached_weights_bytes = save_safetensors_bytes(self.weights)
        print(
            f"[Coordinator] Resumed from {p}: round={self.round_id}, tokens={self.total_tokens:,}",
            flush=True,
        )

    def _save_coordinator_state(self) -> None:
        p = self._coord_state_path()
        tmp = p.with_suffix(".pt.tmp")
        torch.save(
            {
                "round_id": self.round_id,
                "total_tokens": self.total_tokens,
                "weights": self.weights,
                "velocity": self.velocity,
                "config": self.config,
            },
            tmp,
        )
        os.replace(tmp, p)

    def _save_developmental_ckpt(self, avg_loss: float | None) -> None:
        stem = f"round_{self.round_id:04d}_tokens_{self.total_tokens:010d}"
        out = self.dev_dir / f"{stem}.safetensors"
        save_file(self.weights, str(out))
        meta = {
            "round_id": self.round_id,
            "tokens_seen": self.total_tokens,
            "avg_worker_loss": avg_loss,
            "timestamp": time.time(),
        }
        (self.dev_dir / f"{stem}.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"[Coordinator] Saved developmental ckpt: {out.name}", flush=True)

    def get_status(self) -> dict[str, Any]:
        with self.lock:
            return {
                "round_id": self.round_id,
                "total_rounds": self.total_rounds,
                "done": self.round_id >= self.total_rounds,
                "total_tokens": self.total_tokens,
                "pending_workers": sorted(self.pending_deltas.keys()),
                "min_workers": self.min_workers,
            }

    def get_weights(self) -> tuple[int, bytes]:
        with self.lock:
            return self.round_id, self.cached_weights_bytes

    def submit_delta(
        self,
        worker_id: str,
        round_id: int,
        tokens_trained: int,
        train_loss: float,
        delta_bytes: bytes,
    ) -> dict[str, Any]:
        deltas = load_safetensors_bytes(delta_bytes)
        with self.lock:
            if round_id != self.round_id:
                return {
                    "accepted": False,
                    "reason": f"stale round {round_id} != current {self.round_id}",
                    "round_id": self.round_id,
                }
            self.pending_deltas[worker_id] = {k: v.float().cpu() for k, v in deltas.items()}
            self.pending_meta[worker_id] = {
                "tokens_trained": tokens_trained,
                "train_loss": train_loss,
            }
            n_ready = len(self.pending_deltas)
            print(
                f"[Coordinator] Round {self.round_id}: received worker={worker_id} "
                f"({n_ready}/{self.min_workers}) loss={train_loss:.4f} tok={tokens_trained:,}",
                flush=True,
            )

            advanced = False
            if n_ready >= self.min_workers:
                self._apply_outer_step()
                advanced = True

            return {
                "accepted": True,
                "advanced": advanced,
                "round_id": self.round_id,
                "done": self.round_id >= self.total_rounds,
            }

    def _apply_outer_step(self) -> None:
        workers = list(self.pending_deltas.keys())
        k = float(len(workers))
        round_tokens = sum(int(self.pending_meta[w]["tokens_trained"]) for w in workers)
        avg_loss = sum(float(self.pending_meta[w]["train_loss"]) for w in workers) / k

        # Average pseudo-gradients and apply Outer Nesterov Momentum
        mu = self.outer_momentum
        lr = self.outer_lr
        delta_norm_sq = 0.0
        for name in self.param_names:
            avg_delta = torch.zeros_like(self.weights[name])
            for w in workers:
                avg_delta.add_(self.pending_deltas[w][name])
            avg_delta.div_(k)
            delta_norm_sq += float(avg_delta.pow(2).sum().item())

            v = self.velocity[name]
            v.mul_(mu).add_(avg_delta)
            # Nesterov update: theta <- theta - lr * (mu * v_new + avg_delta)
            self.weights[name].sub_(avg_delta + mu * v, alpha=lr)

        self.round_id += 1
        self.total_tokens += round_tokens
        self.pending_deltas.clear()
        self.pending_meta.clear()
        self.cached_weights_bytes = save_safetensors_bytes(self.weights)

        self._save_coordinator_state()
        if self.round_id % self.save_every_rounds == 0 or self.round_id >= self.total_rounds:
            self._save_developmental_ckpt(avg_loss=avg_loss)

        self.logger.log(
            {
                "event": "outer_step",
                "round_id": self.round_id,
                "total_tokens": self.total_tokens,
                "avg_worker_loss": avg_loss,
                "num_workers": int(k),
                "delta_norm": delta_norm_sq**0.5,
            }
        )
        print(
            f"[Coordinator] === OUTER STEP {self.round_id}/{self.total_rounds} === "
            f"tokens={self.total_tokens/1e6:.2f}M | avg_loss={avg_loss:.4f} | "
            f"delta_norm={delta_norm_sq**0.5:.4f}",
            flush=True,
        )


def make_handler(state: DiLoCoState, auth_token: str) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _check_auth(self) -> bool:
            if not auth_token:
                return True
            got = self.headers.get("X-DiLoCo-Token", "")
            if got != auth_token:
                self.send_error(401, "Unauthorized")
                return False
            return True

        def log_message(self, format: str, *args: Any) -> None:
            return  # silence per-request HTTP spam

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            if self.path == "/status":
                body = json.dumps(state.get_status()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/weights":
                round_id, payload = state.get_weights()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("X-Round-Id", str(round_id))
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_error(404, "Not Found")

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            if self.path == "/submit_delta":
                length = int(self.headers.get("Content-Length", "0"))
                payload = self.rfile.read(length)
                worker_id = self.headers.get("X-Worker-Id", "unknown")
                round_id = int(self.headers.get("X-Round-Id", "-1"))
                tokens_trained = int(self.headers.get("X-Tokens-Trained", "0"))
                train_loss = float(self.headers.get("X-Train-Loss", "0.0"))
                res = state.submit_delta(worker_id, round_id, tokens_trained, train_loss, payload)
                body = json.dumps(res).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404, "Not Found")

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="DiLoCo HTTP Coordinator")
    parser.add_argument("--config", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--min-workers", type=int, default=None)
    parser.add_argument("--total-rounds", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--auth-token", default=os.environ.get("DILOCO_TOKEN", ""))
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    dc = config["diloco"]
    state = DiLoCoState(
        config=config,
        min_workers=args.min_workers or int(dc["num_workers"]),
        outer_lr=float(dc["outer_lr"]),
        outer_momentum=float(dc["outer_momentum"]),
        total_rounds=args.total_rounds or int(dc["total_outer_rounds"]),
        save_every_rounds=args.save_every,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state, args.auth_token))
    print(f"[Coordinator] Listening on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
