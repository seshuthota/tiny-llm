"""CIRCUIT_DYNAMICS_PLAN E2 on Modal: the three arms in parallel, one L40S each, train then eval.

Same code as scripts/run_e2.sh (training/train_local_gpu.py, training/sim_diloco.py, scripts/eval_track2.py), run in
a container instead of the laptop GPU. Data lives on the Modal Volume `tinylm-e2` under /data (first 5 py20 shards =
375M tokens, val sets, tokenizer); outputs go to /runs/<arm> and /results/<arm> on the same volume.

  modal volume create tinylm-e2
  modal volume put tinylm-e2 <dir with meta.json, shards, val, tokenizer> /data
  modal run scripts/e2_modal.py::smoke          # GPU / torch check
  modal run --detach scripts/e2_modal.py        # the three arms
  modal volume get tinylm-e2 /results results/e2_modal
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
vol = modal.Volume.from_name("tinylm-e2")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential")
    .pip_install("torch==2.16.0", "numpy==2.5.5", "safetensors==0.8.0", "pyyaml", "matplotlib==3.11.2",
                 "tokenizers==0.23.3")
    .env({"PYTHONPATH": "/repo", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(REPO / "model", "/repo/model", ignore=["__pycache__"])
    .add_local_dir(REPO / "training", "/repo/training", ignore=["__pycache__"])
    .add_local_dir(REPO / "configs", "/repo/configs")
    .add_local_file(REPO / "scripts/eval_track2.py", "/repo/scripts/eval_track2.py")
)
app = modal.App("tinylm-e2", image=image)

D = "/vol/data"
ARMS = {
    "e2-bs131k-cos": ["training/train_local_gpu.py", "--data-dir", D, "--seed", "42", "--compile",
                      "--tokens-per-update", "131072", "--total-tokens", "360.4e6",
                      "--cosine-total-tokens", "360448000", "--ckpt-every-tokens", "13107200", "--keep-resume-at"],
    "e2-sim-const": ["training/sim_diloco.py", "--data-dir", D, "--seed", "42", "--rounds", "55", "--compile"],
    "e2-sim-cos": ["training/sim_diloco.py", "--data-dir", D, "--seed", "42", "--rounds", "55", "--compile", "--cosine"],
}


def sh(cmd: list[str], log: Path) -> None:
    with log.open("a") as f:
        subprocess.run(cmd, cwd="/repo", stdout=f, stderr=subprocess.STDOUT, check=True)


@app.function(gpu="L40S", volumes={"/vol": vol}, timeout=4 * 3600)
def run_arm(name: str) -> str:
    run_dir, out = Path(f"/vol/runs/{name}"), Path(f"/vol/results/{name}")
    run_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    sh(["python", *ARMS[name], "--run-dir", str(run_dir)], run_dir / "train.log")
    vol.commit()
    sh(["python", "scripts/eval_track2.py", "--run-dir", str(run_dir), "--data-dir", D, "--out-dir", str(out),
        "--device", "cuda"], out / "eval.log")
    vol.commit()
    return name


@app.function(gpu="L40S", volumes={"/vol": vol}, timeout=600)
def smoke() -> None:
    import torch
    subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"])
    print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))
    print(sorted(p.name for p in Path(D).iterdir()))
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    print("matmul ok", float((x @ x).float().abs().mean()))
    sh(["python", "training/train_local_gpu.py", "--data-dir", D, "--run-dir", "/tmp/smoke", "--compile",
        "--tokens-per-update", "131072", "--max-steps", "60", "--log-every", "20"], Path("/tmp/smoke.log"))
    print(Path("/tmp/smoke.log").read_text()[-600:])


@app.local_entrypoint()
def main() -> None:
    for name in run_arm.map(list(ARMS)):
        print("finished", name)
