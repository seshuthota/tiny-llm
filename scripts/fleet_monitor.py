"""Monitor & keep awake a fleet of Maritime training sandboxes.

Resets Maritime's 60-minute idle timer by polling each VM every --interval seconds.
Never touches sandboxes outside the explicit --ids or --prefix filter.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from typing import Any


def _run_cmd(cmd: list[str], timeout: int = 30) -> tuple[int, str, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return proc.returncode, proc.stdout, proc.stderr


def list_target_sandboxes(ids: list[str], prefix: str | None) -> list[dict[str, Any]]:
    rc, out, err = _run_cmd(["maritime", "sandboxes", "list", "--json"])
    if rc != 0:
        raise RuntimeError(f"maritime sandboxes list failed: {err.strip()}")
    data = json.loads(out)
    sandboxes = data.get("sandboxes", [])
    matched = []
    for s in sandboxes:
        if ids and s["id"] in ids:
            matched.append(s)
        elif prefix and str(s.get("name", "")).startswith(prefix):
            matched.append(s)
    return matched


def poll_sandbox(sbx_id: str, log_path: str) -> tuple[bool, str]:
    cmd = [
        "maritime",
        "sandbox",
        "exec",
        sbx_id,
        "--timeout-seconds",
        "25",
        "--",
        "bash",
        "-c",
        f'pgrep -f "training.train|diloco_" >/dev/null && echo RUNNING || echo STOPPED; '
        f'tail -n 1 "{log_path}" 2>/dev/null || echo "(no log)"',
    ]
    rc, out, err = _run_cmd(cmd, timeout=35)
    if rc != 0:
        return False, f"exec error: {err.strip()[:80]}"
    lines = [ln.strip() for ln in out.strip().splitlines() if ln.strip()]
    running = len(lines) > 0 and lines[0] == "RUNNING"
    last_line = lines[-1] if len(lines) > 1 else "(empty)"
    return running, last_line


def main() -> None:
    parser = argparse.ArgumentParser(description="Maritime Fleet Monitor & Keepalive")
    parser.add_argument("--ids", nargs="*", default=[], help="Explicit sandbox IDs to monitor")
    parser.add_argument("--prefix", default=None, help="Monitor sandboxes whose name starts with prefix")
    parser.add_argument("--log-path", default="$HOME/maritime-tiny-llm/train.log")
    parser.add_argument("--interval", type=int, default=900, help="Poll interval in seconds (default 900s = 15m)")
    parser.add_argument("--once", action="store_true", help="Poll once and exit")
    args = parser.parse_args()

    if not args.ids and not args.prefix:
        parser.error("Provide --ids or --prefix so unrelated sandboxes are never touched.")

    while True:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        sandboxes = list_target_sandboxes(args.ids, args.prefix)
        print(f"\n=== Maritime Fleet Status ({now}) | {len(sandboxes)} target VM(s) ===", flush=True)
        total_cost = 0.0
        any_running = False
        for s in sandboxes:
            sid = s["id"]
            name = s.get("name", "")
            state = s.get("state", "")
            cost = float(s.get("costSoFarUsd") or 0.0)
            total_cost += cost
            if state in ("running", "paused"):
                running, last_line = poll_sandbox(sid, args.log_path)
                any_running = any_running or running
                proc_str = "RUN" if running else "STOP"
            else:
                proc_str = state.upper()
                last_line = "-"
            print(f"  {sid} ({name:24s}) | {state:7s} | {proc_str:4s} | ${cost:5.2f} | {last_line[:90]}", flush=True)
        print(f"Total target fleet cost so far: ${total_cost:.2f}", flush=True)

        if args.once or (not any_running and len(sandboxes) > 0):
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
