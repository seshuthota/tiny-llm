"""Orchestrate EXTENSION_PLAN evaluations next to the training queue (scripts/run_extension_queue.sh).

* After each Exp B run writes runs/<name>/DONE_360M: Track 2 eval suite on checkpoints <= 360M (tag b360) and the
  Python syntax check at 360M.
* After the queue log says "queue finished": Exp A eval of local-24m-py20-s42 on all checkpoints (tag a1b) and the
  syntax check at 600M / 1B. Then D.3 (causal neurons) once D.2's hard_autointerp.json exists.
Each step's failure is recorded; failed steps are retried once the training queue has finished (GPU free).
"""
import json
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = [("local-24m-py20-s42", "artifacts_local_py20"), ("local-24m-py0-s42", "artifacts_local_py0"),
        ("local-24m-py20-s43", "artifacts_local_py20"), ("local-24m-py0-s43", "artifacts_local_py0")]
STATE = REPO / "results/extension/watch_state.json"
ENV = "PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"


def sh(cmd):
    print(time.strftime("%H:%M:%S"), "RUN", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, cwd=REPO)
    print(time.strftime("%H:%M:%S"), "EXIT", r.returncode, flush=True)
    return r.returncode == 0


def queue_done():
    log = REPO / "runs/extension_queue.log"
    return log.exists() and "queue finished" in log.read_text()


def main():
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    STATE.parent.mkdir(parents=True, exist_ok=True)

    def step(key, ready, cmd, gpu_free_only=False):
        if state.get(key) in ("ok", "fail2") or not ready():
            return
        if gpu_free_only and not queue_done():
            return
        if state.get(key) == "fail" and not queue_done():
            return  # retry only when the GPU is free
        state[key] = "ok" if sh(cmd) else "fail"
        STATE.write_text(json.dumps(state, indent=1))

    while True:
        for name, data in RUNS:
            done = lambda n=name: (REPO / f"runs/{n}/DONE_360M").exists()
            frac = "0.9" if queue_done() else "0.42"
            step(f"eval_b360:{name}", done, f"MODE=eval GPU_FRAC={frac} scripts/extension_eval.sh {name} {data} 359989248 b360")
            step(f"followups_b360:{name}", done, f"MODE=followups GPU_FRAC=0.9 scripts/extension_eval.sh {name} {data} 359989248 b360",
                 gpu_free_only=True)
            step(f"syntax360:{name}", done,
                 f"{ENV} .venv-gpu/bin/python scripts/gpu_capped.py {frac} scripts/python_syntax_eval.py "
                 f"--run-dir runs/{name} --tokens 360e6 --label {name} --out results/extension/python_syntax_{name}.json")
        step("eval_a1b", queue_done, "GPU_FRAC=0.9 scripts/extension_eval.sh local-24m-py20-s42 artifacts_local_py20 "
             "2000000000 a1b 360e6 600e6 800e6 1e9")
        step("syntax_a1b", queue_done, f"{ENV} .venv-gpu/bin/python scripts/python_syntax_eval.py --run-dir "
             "runs/local-24m-py20-s42 --tokens 600e6 1e9 --label local-24m-py20-s42 "
             "--out results/extension/python_syntax_local-24m-py20-s42.json")
        step("d3", lambda: (REPO / "results/track4/hard/hard_autointerp.json").exists(),
             f"{ENV} .venv-gpu/bin/python scripts/gpu_capped.py 0.35 scripts/track4_causal_neurons.py "
             "> results/track4/causal_neurons.log 2>&1")
        keys = [f"eval_b360:{n}" for n, _ in RUNS] + [f"followups_b360:{n}" for n, _ in RUNS] + [f"syntax360:{n}" for n, _ in RUNS] + ["eval_a1b", "syntax_a1b", "d3"]
        if all(state.get(k) == "ok" for k in keys):
            print("all evaluations done", flush=True)
            return
        if queue_done() and all(state.get(k) in ("ok", "fail2") for k in keys):
            return
        if queue_done():  # second failure after the queue: give up on that step
            for k in keys:
                if state.get(k) == "fail" and state.get(k + ":tried_free"):
                    state[k] = "fail2"
                elif state.get(k) == "fail":
                    state[k + ":tried_free"] = True
            STATE.write_text(json.dumps(state, indent=1))
        time.sleep(60)


if __name__ == "__main__":
    main()
