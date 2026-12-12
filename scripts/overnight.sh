#!/usr/bin/env bash
# overnight.sh — self-restarting overnight training run.
#
# Phase 0: import external Rust tasks (verifier-first admission).
# Phase 1: repeated loop cycles; after each cycle: serve the freshest LoRA
#          adapter (so the next cycle solves with the improved model) and
#          write a report between trainings.
#
# Env: OVERNIGHT_HOURS (default 7), LOOP_BUDGET (seconds per cycle, default 1800)
set -uo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source .venv-train/bin/activate

HOURS="${OVERNIGHT_HOURS:-7}"
DEADLINE=$(( $(date +%s) + HOURS * 3600 ))
REPORTS=runs/reports
mkdir -p "$REPORTS"
SERVER="$HOME/projects/llama.cpp/build/bin/llama-server"
MODEL=models/Qwen3-4B-Instruct-2507-IQ4_XS.gguf
PORT=18095

start_server() { # $1 = optional lora gguf
    local pid; pid=$(pgrep -x llama-server) && kill "$pid"
    sleep 2
    local lora=()
    [[ -n "${1:-}" ]] && lora=(--lora "$1")
    nohup "$SERVER" -m "$MODEL" --host 0.0.0.0 --port "$PORT" -c 32768 -ngl 999 \
        --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 "${lora[@]}" \
        > /tmp/llama-student.log 2>&1 &
    for _ in $(seq 1 90); do
        curl -sf --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null && return 0
        sleep 1
    done
    return 1
}

report() {
    local ts; ts=$(date +%Y%m%d-%H%M)
    {
        echo "# self-ed report $ts"
        cargo run -q -- report
        echo
        cargo run -q -- eval --suite holdout_rust
    } > "$REPORTS/report_$ts.txt" 2>&1
    echo "[overnight] report: $REPORTS/report_$ts.txt"
}

# --- Phase 0: external task import (once) -----------------------------------
if [[ ! -f runs/.external_imported ]]; then
    echo "[overnight] phase 0: importing external Rust tasks"
    python3 scripts/import_external_rust.py --limit 300 > /tmp/external_import.jsonl
    cargo run -q -- -c configs/override-laptop.yaml import /tmp/external_import.jsonl 2>&1 | tee -a "$REPORTS/import.log"
    touch runs/.external_imported
fi

# --- Phase 1: cycles ----------------------------------------------------------
start_server ""  # clean baseline model for the first cycle

while [[ $(date +%s) -lt $DEADLINE ]]; do
    echo "[overnight] cycle start $(date +%H:%M)"
    cargo run -q -- -c configs/override-laptop.yaml loop \
        --time-budget "${LOOP_BUDGET:-1800}" >> /tmp/loop-overnight.log 2>&1

    # Serve the freshest trained adapter, if one exists and is converted.
    latest=$(ls -dt runs/work/adapters_m_v* 2>/dev/null | head -1)
    if [[ -n "$latest" && -f "$latest/adapter_model.safetensors" ]]; then
        gguf="runs/work/$(basename "$latest").gguf"
        if [[ ! -f "$gguf" ]]; then
            python "$HOME/projects/llama.cpp/convert_lora_to_gguf.py" "$latest" \
                --base models/base-hf --outfile "$gguf" >> /tmp/convert.log 2>&1
        fi
        if [[ -f "$gguf" ]]; then
            start_server "$gguf" && echo "[overnight] serving $gguf"
        fi
    fi

    report
    sleep 30
done

echo "[overnight] deadline reached, stopping"