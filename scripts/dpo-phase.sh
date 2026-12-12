#!/usr/bin/env bash
# dpo-phase.sh — ORPO/DPO stage after the SFT overnight run.
#
# Waits for selfed-overnight to finish (force-stops it after a grace period),
# frees VRAM, builds the preference dataset from all verified trajectories,
# runs ORPO training (no reference model -> fits 8 GB), serves the resulting
# adapter, and writes a report.
set -uo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source .venv-train/bin/activate

REPORTS=runs/reports
mkdir -p "$REPORTS"
LOG="$REPORTS/dpo-phase.log"
SERVER="$HOME/projects/llama.cpp/build/bin/llama-server"
MODEL=models/Qwen3-4B-Instruct-2507-IQ4_XS.gguf
PORT=18095

log() { echo "[dpo] $*" | tee -a "$LOG"; }

# --- Wait for the overnight SFT service to finish ----------------------------
for _ in $(seq 1 40); do # up to 20 minutes
    systemctl --user is-active --quiet selfed-overnight || break
    sleep 30
done
if systemctl --user is-active --quiet selfed-overnight; then
    log "overnight still active after grace period; stopping it"
    systemctl --user stop selfed-overnight
    sleep 5
fi

# --- Free VRAM for training ---------------------------------------------------
pid=$(pgrep -x llama-server) && kill "$pid"
sleep 3

# --- Preference dataset + ORPO training ---------------------------------------
log "building preference dataset"
cargo run -q -- -c configs/override-laptop.yaml pref-dataset 2>&1 | tee -a "$LOG"

log "ORPO training (stage=dpo, pref_loss=orpo, no reference model)"
cargo run -q -- -c configs/override-laptop.yaml train --pref 2>&1 | tee -a "$LOG"

# --- Serve the freshest adapter ------------------------------------------------
latest=$(ls -dt runs/work/adapters_m_v* 2>/dev/null | head -1)
if [[ -z "$latest" ]]; then
    log "no adapter found; aborting serve step"
    exit 1
fi
gguf="runs/work/$(basename "$latest").gguf"
log "converting $latest -> $gguf"
python "$HOME/projects/llama.cpp/convert_lora_to_gguf.py" "$latest" \
    --base models/base-hf --outfile "$gguf" >> "$LOG" 2>&1

nohup "$SERVER" -m "$MODEL" --host 0.0.0.0 --port "$PORT" -c 32768 -ngl 999 \
    --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --lora "$gguf" \
    > /tmp/llama-student.log 2>&1 &
for _ in $(seq 1 90); do
    curl -sf --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null && break
    sleep 1
done
log "serving $gguf"

# --- Report ---------------------------------------------------------------------
ts=$(date +%Y%m%d-%H%M)
{
    echo "# dpo-phase report $ts"
    cargo run -q -- report
    echo
    cargo run -q -- eval --suite holdout_rust
} > "$REPORTS/report_$ts.txt" 2>&1
log "done; report: $REPORTS/report_$ts.txt"