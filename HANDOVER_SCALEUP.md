# Agent Handover: Multi-VM Scale-Up (Track 1 Scaling Sweep + Track 2 47M DiLoCo)

This handover lets an agent autonomously execute **Track 1 (6-VM Scaling / Multi-Seed / Modern Architecture Sweep)** and **Track 2 (Flagship 47M-Parameter 3-Domain DiLoCo Run across 8 Worker VMs + 1 Coordinator VM)** on Maritime while leaving all existing sandboxes untouched.

---

## 0. Hard Safety & Cost Rules (READ FIRST)

1. **DO NOT TOUCH existing unrelated or in-flight sandboxes:**
   - `sbx-uj7yy7dsyjzzzy6j` (`tiny-mech-discovery`) — DO NOT TOUCH
   - `sbx-jfs36mxvksiyrg3r` (`autosim-weather-big`) — DO NOT TOUCH
   - `sbx-746rbg5zlzjlmiyn` (`maritime-tinylm-v1`) — managed by its own agent, DO NOT TOUCH
2. **Budget & Expiration:**
   - Account has **$98.96 compute credit** (Growth plan, **expires Jan 2**) + **$50.00 AI credit**.
   - **Track 1 budget:** `~$8.50 – $12.00` (6 `xlarge` VMs).
   - **Track 2 budget:** `~$0.25` for data prep + 2-VM smoke test, then `~$28 – $38` for the full 8-worker 47M DiLoCo run.
   - **Guardrail:** Run `maritime billing status --json` when total account spend nears `$20` to confirm `capCents: 2000` is only the unused trial field and does not throttle Growth credits.
   - **MANDATORY:** Download all deliverables locally and **`maritime sandbox kill`** every VM you create as soon as it finishes (and strictly before **Jan 2**).
3. **Mandatory CPU Performance Flags (14× speedup on Maritime Xeon AVX2+FMA):**
   - **ALWAYS** run with `OMP_WAIT_POLICY=PASSIVE` + `--ddp-ranks 4 --threads 3`.
   - **NEVER** run single-process `--threads 16` (391 tok/s — 14× slower due to OpenMP contention).
   - **NEVER** enable `bf16` (62 tok/s — no AVX-512/AMX BF16 on this Xeon).
   - **ALWAYS** pin `tokenizers>=0.19.0,<1.0.0` (do not install `tokenizers==1.0.1`).
4. **Maritime Idle Timer (60 min):**
   - Background processes do **NOT** reset the 60-minute idle timer.
   - **ALWAYS** keep `scripts/fleet_monitor.py --prefix <prefix> --interval 900` running locally (or use `maritime sandbox update <id> --keep-awake` if supported) while VMs are training.
5. **Local Repo Path:** `/home/curious/Documents/hermes-projects/maritime-tiny-llm` (all 9 unit/integration tests pass locally).

---

## 1. Track 1 — Parallel Scaling, Multi-Seed & Modern Arch Sweep (6 `xlarge` VMs, ~$8.50–$12)

### Smart Optimization: Build 1 Base Snapshot, Clone 6 VMs in Seconds!
Instead of installing PyTorch + tokenizing TinyStories 6 separate times, create **1 seed VM**, install `.venv`, build `data/artifacts/{tokenizer.json,train.bin,val.bin}` (`seed=42`, bit-for-bit identical to the running 9M v1!), save a Maritime snapshot, then clone all 6 VMs from that snapshot!

#### Step 1.1 — Create Seed VM, Upload Repo, Install Deps & Prep TinyStories Data (~3 min, ~$0.01)
```bash
cd /home/curious/Documents/hermes-projects/maritime-tiny-llm
tar --exclude='.venv' --exclude='__pycache__' --exclude='.pytest_cache' \
    --exclude='*.egg-info' --exclude='results*' --exclude='checkpoints*' \
    --exclude='data/artifacts*' -czf /tmp/tinylm_scaleup.tar.gz .

SEED_ID=$(maritime sandboxes create --name tinylm-t1-base --size xlarge --disk 50 --idle 60m --on-idle pause --time-limit 24h --json | jq -r '.id')
echo "SEED_ID=$SEED_ID"

maritime sandbox cp /tmp/tinylm_scaleup.tar.gz "${SEED_ID}:/home/user/tinylm_scaleup.tar.gz"
maritime sandbox exec "$SEED_ID" --timeout-seconds 600 -- bash -c '
set -e
mkdir -p ~/maritime-tiny-llm
tar -xzf ~/tinylm_scaleup.tar.gz -C ~/maritime-tiny-llm
cd ~/maritime-tiny-llm
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python numpy pyyaml safetensors "tokenizers>=0.19.0,<1.0.0" datasets huggingface_hub matplotlib tqdm pytest
uv pip install --python .venv/bin/python -e ".[dev]" --no-deps --no-build-isolation
.venv/bin/pytest -q
.venv/bin/python -m data.tokenizer --output data/artifacts/tokenizer.json --num-stories 200000 --vocab-size 10000 --seed 42
.venv/bin/python -m data.prepare --tokenizer data/artifacts/tokenizer.json --artifacts-dir data/artifacts --train-tokens 150000000 --val-tokens 1000000 --seed 42
.venv/bin/python -m evaluation.build_diagnostics --tokenizer data/artifacts/tokenizer.json --output evaluation/diagnostics_data.json
'
```
*(Note: we prepare **150M** train tokens so both the 100M runs and the 150M `18M`-param runs share the exact same snapshot!)*

#### Step 1.2 — Save Snapshot & Kill Seed VM
```bash
maritime sandbox save "$SEED_ID" --name tinylm-t1-ready
maritime sandbox kill "$SEED_ID"
```

#### Step 1.3 — Launch All 6 Track 1 VMs in Parallel
Each VM clones `tinylm-t1-ready` and launches immediately with `OMP_WAIT_POLICY=PASSIVE` + `--ddp-ranks 4 --threads 3`:

| Name | Config | Seed Override | Target Tokens | Est. Wall-Clock | Est. Cost |
| :--- | :--- | :---: | ---: | ---: | ---: |
| `tinylm-t1-3m` | `configs/tinylm_3m.yaml` | 42 | 100M | ~2.5–4 h | ~$0.50 |
| `tinylm-t1-9m-s101` | `configs/tinylm_9m.yaml` | **101** | 100M | ~5.5–9 h | ~$1.20 |
| `tinylm-t1-9m-s202` | `configs/tinylm_9m.yaml` | **202** | 100M | ~5.5–9 h | ~$1.20 |
| `tinylm-t1-9m-modern` | `configs/tinylm_9m_modern.yaml` | 42 | 100M | ~5.5–9 h | ~$1.20 |
| `tinylm-t1-18m` | `configs/tinylm_18m.yaml` | 42 | 150M | ~14–18 h | ~$2.80 |
| `tinylm-t1-18m-modern` | `configs/tinylm_18m_modern.yaml` | 42 | 150M | ~14–18 h | ~$2.80 |

```bash
launch_t1() {
  local NAME=$1
  local CFG=$2
  local SEED=$3
  local ID
  ID=$(maritime sandboxes create --name "$NAME" --from tinylm-t1-ready --size xlarge --disk 50 --idle 60m --on-idle pause --time-limit 24h --json | jq -r '.id')
  echo "Created $NAME -> $ID"
  maritime sandbox exec "$ID" --background -- bash -c "
    cd ~/maritime-tiny-llm
    sed -i 's/seed: 42/seed: ${SEED}/' ${CFG}
    export OMP_WAIT_POLICY=PASSIVE
    nohup .venv/bin/python -u -m training.train --config ${CFG} --ddp-ranks 4 --threads 3 > train.log 2>&1 &
  "
}

launch_t1 tinylm-t1-3m        configs/tinylm_3m.yaml        42
launch_t1 tinylm-t1-9m-s101   configs/tinylm_9m.yaml        101
launch_t1 tinylm-t1-9m-s202   configs/tinylm_9m.yaml        202
launch_t1 tinylm-t1-9m-modern configs/tinylm_9m_modern.yaml 42
launch_t1 tinylm-t1-18m       configs/tinylm_18m.yaml       42
launch_t1 tinylm-t1-18m-modern configs/tinylm_18m_modern.yaml 42
```

#### Step 1.4 — Monitor & Keep All 6 Track 1 VMs Awake
Run locally (resets the 60-min idle timer on all 6 VMs every 15 minutes):
```bash
cd /home/curious/Documents/hermes-projects/maritime-tiny-llm
.venv/bin/python scripts/fleet_monitor.py --prefix tinylm-t1- --interval 900
```

#### Step 1.5 — Download Deliverables & Kill Each Track 1 VM as It Finishes
As each VM finishes (check `tail -n 5 train.log` shows final step reached):
```bash
# For each completed NAME / ID:
mkdir -p runs/${NAME}
maritime sandbox exec "$ID" -- bash -c 'cd ~/maritime-tiny-llm && tar -czf /tmp/deliverables.tar.gz checkpoints/developmental results train.log'
maritime sandbox cp "${ID}:/tmp/deliverables.tar.gz" "runs/${NAME}/deliverables.tar.gz"
tar -xzf "runs/${NAME}/deliverables.tar.gz" -C "runs/${NAME}/"
maritime sandbox kill "$ID"
```

---

## 2. Track 2 — Flagship 47M-Parameter 3-Domain DiLoCo Run (1 Coordinator + 8 Worker VMs, ~$28–$38)

**Model:** `configs/tinylm_50m_modern.yaml` (**46,936,576 params**, 12L, d=512, 8H, SwiGLU d_ff=1408, RoPE, RMSNorm, `seq_len=512`, `vocab=16384`).
**Dataset (3-domain ungated mix):** `45% cosmopedia-v2`, `35% fineweb-edu-dedup`, `20% codeparrot/codeparrot-clean` (600M total tokens across 8 disjoint shards = 75M tokens/shard, plus separate `val_cosmopedia.bin`, `val_fineweb.bin`, `val_python.bin`).

### Phase 2A — Create Coordinator VM, Prep 3-Domain Shards & Expose Port 8080 (~20 min, ~$0.10)

```bash
DILOCO_TOKEN=$(openssl rand -hex 16)
echo "SAVE THIS TOKEN (do not commit): $DILOCO_TOKEN"

# Coordinator needs ~15 GB disk for 8 shards + checkpoints; xlarge for fast initial tokenization
COORD_ID=$(maritime sandboxes create --name tinylm-t2-coord --size xlarge --disk 80 --idle 60m --on-idle pause --time-limit 24h --json | jq -r '.id')
echo "COORD_ID=$COORD_ID"

maritime sandbox cp /tmp/tinylm_scaleup.tar.gz "${COORD_ID}:/home/user/tinylm_scaleup.tar.gz"
maritime sandbox exec "$COORD_ID" --timeout-seconds 1800 -- bash -c '
set -e
mkdir -p ~/maritime-tiny-llm
tar -xzf ~/tinylm_scaleup.tar.gz -C ~/maritime-tiny-llm
cd ~/maritime-tiny-llm
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python numpy pyyaml safetensors "tokenizers>=0.19.0,<1.0.0" datasets huggingface_hub matplotlib tqdm pytest
uv pip install --python .venv/bin/python -e ".[dev]" --no-deps --no-build-isolation
.venv/bin/python -m data.prepare_multidomain \
  --artifacts-dir data/artifacts_multidomain \
  --vocab-size 16384 \
  --num-shards 8 \
  --tokens-per-shard 75000000 \
  --val-tokens-per-domain 500000 \
  --seed 42
ls -lh data/artifacts_multidomain/
'
```

**Save a worker snapshot from `COORD_ID`** (contains `.venv`, repo, and all 8 pre-tokenized shards so all 8 workers boot in seconds with zero downloading!):
```bash
maritime sandbox save "$COORD_ID" --name tinylm-t2-ready
```

Get the public HTTPS URL for Coordinator port `8080`:
```bash
COORD_URL=$(maritime sandbox url "$COORD_ID" 8080 --public | tr -d '\r\n')
echo "COORD_URL=$COORD_URL"
```

### Phase 2B — Mandatory 10-Minute 2-VM DiLoCo Smoke Test (~$0.06)

Verify outer sync, auth token, and loss drop across 2 workers before launching 8 workers:
```bash
# Start coordinator in 2-worker, 2-round smoke-test mode
maritime sandbox exec "$COORD_ID" --background -- bash -c "
  cd ~/maritime-tiny-llm
  rm -rf checkpoints_50m results_50m
  nohup .venv/bin/python -u -m distributed.diloco_coordinator \
    --config configs/tinylm_50m_modern.yaml \
    --port 8080 \
    --min-workers 2 \
    --total-rounds 2 \
    --save-every 1 \
    --auth-token '${DILOCO_TOKEN}' > coord.log 2>&1 &
"

sleep 5
curl -s -H "X-DiLoCo-Token: ${DILOCO_TOKEN}" "${COORD_URL}/status" && echo ""

# Launch 2 smoke-test workers (5 inner steps each)
for i in 0 1; do
  WID=$(maritime sandboxes create --name "tinylm-t2-w0${i}" --from tinylm-t2-ready --size xlarge --disk 60 --idle 60m --on-idle pause --time-limit 24h --json | jq -r '.id')
  echo "Worker w0${i} -> $WID"
  maritime sandbox exec "$WID" --background -- bash -c "
    cd ~/maritime-tiny-llm
    export OMP_WAIT_POLICY=PASSIVE
    nohup .venv/bin/python -u -m distributed.diloco_worker \
      --config configs/tinylm_50m_modern.yaml \
      --worker-id w0${i} \
      --shard data/artifacts_multidomain/train_shard_0${i}.bin \
      --coordinator-url '${COORD_URL}' \
      --ddp-ranks 4 --threads 3 \
      --inner-steps 5 \
      --auth-token '${DILOCO_TOKEN}' > train.log 2>&1 &
  "
done
```
**Pass criteria for Phase 2B:**
- Poll `curl -s -H "X-DiLoCo-Token: ${DILOCO_TOKEN}" "${COORD_URL}/status"` until `"done": true` and `"round_id": 2`.
- Check `coord.log` shows two `=== OUTER STEP ===` lines with decreasing `avg_loss`.
- If smoke test passes, **keep `tinylm-t2-w00` and `tinylm-t2-w01` alive** to reuse in Phase 2C!

### Phase 2C — Full 8-Worker 47M DiLoCo Launch (~590M Tokens, ~15–19 hrs, ~$28–$35)

1. Reset smoke-test coordinator state and restart coordinator for **8 workers × 90 outer rounds** (`8 × 50 steps × 16,384 tok = 6.55M tok/round` → **`589.8M tokens`**):
```bash
maritime sandbox exec "$COORD_ID" -- bash -c 'pkill -f diloco_coordinator || true; cd ~/maritime-tiny-llm && rm -rf checkpoints_50m results_50m coord.log'
maritime sandbox exec "$COORD_ID" --background -- bash -c "
  cd ~/maritime-tiny-llm
  nohup .venv/bin/python -u -m distributed.diloco_coordinator \
    --config configs/tinylm_50m_modern.yaml \
    --port 8080 \
    --min-workers 8 \
    --total-rounds 90 \
    --save-every 5 \
    --auth-token '${DILOCO_TOKEN}' > coord.log 2>&1 &
"
```

2. Create remaining 6 workers (`tinylm-t2-w02` .. `tinylm-t2-w07`) and launch all 8 workers (`w00`..`w07`):
```bash
for i in 0 1 2 3 4 5 6 7; do
  WID=$(maritime sandboxes create --name "tinylm-t2-w0${i}" --from tinylm-t2-ready --size xlarge --disk 60 --idle 60m --on-idle pause --time-limit 24h --json | jq -r '.id')
  echo "Launching worker w0${i} ($WID)"
  maritime sandbox exec "$WID" --background -- bash -c "
    pkill -f diloco_worker || true
    cd ~/maritime-tiny-llm
    export OMP_WAIT_POLICY=PASSIVE
    nohup .venv/bin/python -u -m distributed.diloco_worker \
      --config configs/tinylm_50m_modern.yaml \
      --worker-id w0${i} \
      --shard data/artifacts_multidomain/train_shard_0${i}.bin \
      --coordinator-url '${COORD_URL}' \
      --ddp-ranks 4 --threads 3 \
      --inner-steps 50 \
      --auth-token '${DILOCO_TOKEN}' > train.log 2>&1 &
  "
done
```

3. **Monitor & Keep All 9 Track 2 VMs Awake:**
```bash
.venv/bin/python scripts/fleet_monitor.py --prefix tinylm-t2- --interval 900
```
*(Also check `curl -s -H "X-DiLoCo-Token: ${DILOCO_TOKEN}" "${COORD_URL}/status"` to watch `round_id` advance `0 -> 90`.)*

4. **Fault Recovery:**
   - If any worker VM crashes or stalls, simply re-run its `diloco_worker` command — it automatically pulls the current `round_id` weights from `COORD_URL` and rejoins cleanly.
   - If the Coordinator VM restarts, re-running `diloco_coordinator` automatically resumes from `checkpoints_50m/coordinator_state.pt`.

5. **Download All 47M Deliverables & Kill All 9 Track 2 VMs:**
```bash
mkdir -p runs/tinylm-50m-diloco
maritime sandbox exec "$COORD_ID" -- bash -c 'cd ~/maritime-tiny-llm && tar -czf /tmp/diloco_deliverables.tar.gz checkpoints_50m/developmental results_50m coord.log data/artifacts_multidomain/tokenizer.json data/artifacts_multidomain/meta.json data/artifacts_multidomain/val_*.bin'
maritime sandbox cp "${COORD_ID}:/tmp/diloco_deliverables.tar.gz" runs/tinylm-50m-diloco/deliverables.tar.gz
tar -xzf runs/tinylm-50m-diloco/deliverables.tar.gz -C runs/tinylm-50m-diloco/

# Kill all Track 2 VMs once verified extracted locally:
for NAME in tinylm-t2-coord tinylm-t2-w00 tinylm-t2-w01 tinylm-t2-w02 tinylm-t2-w03 tinylm-t2-w04 tinylm-t2-w05 tinylm-t2-w06 tinylm-t2-w07; do
  maritime sandbox kill "$NAME" || true
done
```

---

## 3. Progress Report Format (Send Updates Back Like This)

When reporting status back to the user / lead agent, include:
1. **Track & Active VMs:** list of VM names, states, and `costSoFarUsd` (plus `maritime billing status --json` total `usedCents`).
2. **Per-VM / Coordinator Progress:**
   - Track 1: `step / total_steps`, `tokens M`, `loss`, `tok/s`, ETA.
   - Track 2: `round_id / 90`, `total_tokens M`, `avg_worker_loss`, per-worker `tok/s`, ETA.
3. **Any Anomalies:** host throughput dips, paused VMs resumed, or concurrent-sandbox limits hit.
