# Agent Handover: Track 2 — 24M-Param 3-Domain DiLoCo Long Run (360M Tokens)

All setup, 600M-token 3-domain data sharding, snapshot creation, and 2-VM DiLoCo HTTPS smoke testing are **100% DONE and VERIFIED**. Your job is to launch, monitor, recover if needed, download deliverables, and clean up the **8-worker 24M-parameter DiLoCo long run**.

---

## 1. Pre-Built Assets (Already Ready on Maritime)

- **Local repo:** `/home/curious/Documents/hermes-projects/maritime-tiny-llm`
- **Model config:** `configs/tinylm_25m_diloco.yaml`
  - **23,994,240 total params** (17,702,784 non-emb)
  - 10 layers, `d_model=384`, 8 heads, `SwiGLU` (`d_ff=1024`), `RoPE`, `RMSNorm`, `seq_len=256`, `vocab_size=16384`, tied embeddings, `doc_masking=true`.
  - **DiLoCo schedule:** `8 workers × 50 inner steps × 16,384 tok = 6.55M tok/round × 55 outer rounds = 360.4M tokens`.
- **Coordinator VM (paused at `$0/hr`, resumes automatically on first `exec`):**
  - **ID:** `sbx-qevxzhezibgdrhsy` (`tinylm-t2-coord`)
  - **Public HTTPS Port 8080 URL:** `https://8080-sbx-qevxzhezibgdrhsy.h11.sb.mtm.sh`
  - **Auth Token file (local, chmod 600, DO NOT COMMIT/PRINT):** `/tmp/diloco_token.txt`
- **Worker Base Snapshot:** `tinylm-t2-ready`
  - Contains `.venv` (PyTorch CPU + `tokenizers==0.23.3` + editable repo) AND all **8 disjoint 3-domain shards** (`data/artifacts_multidomain/train_shard_00.bin .. train_shard_07.bin`, 75M tokens each = 600M total, `45% cosmopedia-v2 + 35% fineweb-edu-dedup + 20% code-search-net-python`) + `tokenizer.json` + `val_{cosmopedia,fineweb,python}.bin`.
  - **Note:** `configs/tinylm_25m_diloco.yaml` is already on `sbx-qevxzhezibgdrhsy`; copy it (968 bytes) to each cloned worker via `maritime sandbox cp` right after creating the worker.

---

## 2. Safety & Performance Rules

1. **DO NOT TOUCH** unrelated or Track 1 sandboxes:
   - `sbx-jfs36mxvksiyrg3r` (`autosim-weather-big`)
   - `sbx-746rbg5zlzjlmiyn` (`maritime-tinylm-v1`)
   - Any `tinylm-t1-*` sandboxes (Track 1's agent manages those).
2. **Wait for Track 1 (Recommended) OR Launch Anytime:**
   - Launching after Track 1's 6 VMs finish avoids shared-host CPU contention and runs ~2×–3× faster (~700–1,200 tok/s per worker → **~10–15 hrs wall-clock, ~$16–$24 total**).
   - Check `maritime sandboxes list --json` first if you want to wait for `tinylm-t1-*` to finish.
3. **Mandatory CPU Flags:** `OMP_WAIT_POLICY=PASSIVE` + `--ddp-ranks 4 --threads 3` (never `t=16` or `bf16`).
4. **Idle Timer Keepalive:** Background jobs do NOT reset Maritime's 60-minute idle timer. Always run `scripts/fleet_monitor.py --prefix tinylm-t2- --interval 900` while training.
5. **NEVER use `pkill -f diloco_...` inside `bash -c`** (it kills its own subshell!). Always use `pkill -f "[d]iloco_coordinator"` or `pkill -f "[d]iloco_worker"`.
6. **Budget Guardrail:** Check `maritime billing status --json` when total account spend nears `$20` to confirm `capCents: 2000` is only the unused trial field and does not throttle the `$100` Growth credit pool. Kill all VMs before **Jan 2**.

---

## 3. Step-by-Step Launch Commands

### Step 1 — Start the DiLoCo Coordinator on `sbx-qevxzhezibgdrhsy`
```bash
cd /home/curious/Documents/hermes-projects/maritime-tiny-llm
DILOCO_TOKEN=$(cat /tmp/diloco_token.txt)
COORD_ID="sbx-qevxzhezibgdrhsy"
COORD_URL="https://8080-sbx-qevxzhezibgdrhsy.h11.sb.mtm.sh"

# Resume & launch Coordinator for 8 workers x 55 outer rounds (~360M tokens)
maritime sandbox exec "$COORD_ID" --background -- bash -c "
  cd ~/maritime-tiny-llm
  rm -rf checkpoints_25m results_25m coord.log
  nohup .venv/bin/python -u -m distributed.diloco_coordinator \
    --config configs/tinylm_25m_diloco.yaml \
    --port 8080 \
    --min-workers 8 \
    --total-rounds 55 \
    --save-every 5 \
    --auth-token '${DILOCO_TOKEN}' > coord.log 2>&1 &
"

sleep 8
curl -s -H "X-DiLoCo-Token: ${DILOCO_TOKEN}" "${COORD_URL}/status" && echo ""
```
Verify output shows: `{"round_id": 0, "total_rounds": 55, "done": false, ... "min_workers": 8}`.

### Step 2 — Clone & Launch All 8 Worker VMs (`tinylm-t2-w00` .. `tinylm-t2-w07`)
```bash
for i in 0 1 2 3 4 5 6 7; do
  WID=$(maritime sandboxes create \
    --name "tinylm-t2-w0${i}" \
    --from tinylm-t2-ready \
    --size xlarge --disk 80 \
    --idle 60m --on-idle pause --time-limit 24h --json \
    | .venv/bin/python -c 'import sys,json; print(json.load(sys.stdin)["id"])')
  echo "Worker w0${i} -> $WID"
  maritime sandbox cp configs/tinylm_25m_diloco.yaml "${WID}:/home/user/maritime-tiny-llm/configs/tinylm_25m_diloco.yaml"
  maritime sandbox exec "$WID" --background -- bash -c "
    cd ~/maritime-tiny-llm
    export OMP_WAIT_POLICY=PASSIVE
    nohup .venv/bin/python -u -m distributed.diloco_worker \
      --config configs/tinylm_25m_diloco.yaml \
      --worker-id w0${i} \
      --shard data/artifacts_multidomain/train_shard_0${i}.bin \
      --coordinator-url '${COORD_URL}' \
      --ddp-ranks 4 --threads 3 \
      --inner-steps 50 \
      --auth-token '${DILOCO_TOKEN}' > train.log 2>&1 &
  "
done
```

### Step 3 — Monitor & Keep All 9 VMs Awake (~10–15 hrs)
```bash
# Keep all tinylm-t2-* VMs awake (resets 60-min idle timer every 15 min)
.venv/bin/python scripts/fleet_monitor.py --prefix tinylm-t2- --interval 900
```
Check global DiLoCo progress anytime:
```bash
DILOCO_TOKEN=$(cat /tmp/diloco_token.txt)
curl -s -H "X-DiLoCo-Token: ${DILOCO_TOKEN}" "https://8080-sbx-qevxzhezibgdrhsy.h11.sb.mtm.sh/status" && echo ""
maritime sandbox exec sbx-qevxzhezibgdrhsy -- tail -n 10 ~/maritime-tiny-llm/coord.log
```

### Step 4 — Fault Recovery (If Any VM Pauses or Crashes)
- **Worker crash/pause:** Just re-run its `diloco_worker` command on its shard — it automatically pulls the latest global weights for the current `round_id` and rejoins cleanly.
- **Coordinator crash/pause:** Re-run `diloco_coordinator` WITHOUT deleting `checkpoints_25m` — it automatically resumes from `checkpoints_25m/coordinator_state.pt`!
- **Time-limit approaching 24h:** Extend any running VM with `maritime sandboxes extend <id> --time-limit 12h`.

### Step 5 — Download Deliverables & Kill All 9 VMs When `"done": true` (`round_id == 55`)
```bash
mkdir -p runs/tinylm-25m-diloco
maritime sandbox exec sbx-qevxzhezibgdrhsy -- bash -c '
  cd ~/maritime-tiny-llm
  tar -czf /tmp/diloco_25m_deliverables.tar.gz \
    checkpoints_25m/developmental results_25m coord.log \
    data/artifacts_multidomain/tokenizer.json \
    data/artifacts_multidomain/meta.json \
    data/artifacts_multidomain/val_*.bin
'
maritime sandbox cp sbx-qevxzhezibgdrhsy:/tmp/diloco_25m_deliverables.tar.gz runs/tinylm-25m-diloco/deliverables.tar.gz
tar -xzf runs/tinylm-25m-diloco/deliverables.tar.gz -C runs/tinylm-25m-diloco/
ls -lh runs/tinylm-25m-diloco/checkpoints_25m/developmental/

# Kill all 9 Track 2 VMs once local extraction is verified:
for NAME in tinylm-t2-coord tinylm-t2-w00 tinylm-t2-w01 tinylm-t2-w02 tinylm-t2-w03 tinylm-t2-w04 tinylm-t2-w05 tinylm-t2-w06 tinylm-t2-w07; do
  maritime sandbox kill "$NAME" || true
done
```
*(After downloading, run per-domain validation eval on `val_cosmopedia.bin`, `val_fineweb.bin`, and `val_python.bin` across all 12 developmental checkpoints!)*
