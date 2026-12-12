#!/usr/bin/env bash
# ab-eval.sh — honest base-vs-candidate comparison on the fresh holdout.
#
# The old 8-task holdout leaked into dpref_v1 (m_v3 training), so it is
# retired; this evaluates on the fresh holdout_gen tasks neither model has
# seen. Runs candidate first (server keeps its adapter), then base (adapter
# removed), then restores the candidate. Writes a comparison report.
set -uo pipefail
cd "$(dirname "$0")/.."

SERVER="$HOME/projects/llama.cpp/build/bin/llama-server"
MODEL=models/Qwen3-4B-Instruct-2507-IQ4_XS.gguf
CANDIDATE_LORA="${1:-runs/work/adapters_m_v3.gguf}"
CANDIDATE_NAME="${2:-m_v3}"
PORT=18095
REPORT="runs/reports/ab_eval_$(date +%Y%m%d-%H%M).txt"

start_server() { # $1 = lora gguf or "" for base
    local pid; pid=$(pgrep -x llama-server) && kill "$pid"
    sleep 2
    local la=()
    [[ -n "$1" ]] && la=(--lora "$1")
    nohup "$SERVER" -m "$MODEL" --host 0.0.0.0 --port "$PORT" -c 32768 -ngl 999 \
        --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 "${la[@]}" \
        > /tmp/llama-student.log 2>&1 &
    for _ in $(seq 1 90); do
        curl -sf --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null && return 0
        sleep 1
    done
    return 1
}

{
    echo "# A/B eval: $CANDIDATE_NAME vs base — fresh holdout ($(date))"
    echo
    echo "## $CANDIDATE_NAME (adapter: $CANDIDATE_LORA)"
    start_server "$CANDIDATE_LORA" || { echo "server failed to start (candidate)"; exit 1; }
    cargo run -q -- -c configs/override-eval.yaml eval --model "$CANDIDATE_NAME" --suite holdout_rust
    echo
    echo "## base (no adapter)"
    start_server "" || { echo "server failed to start (base)"; exit 1; }
    cargo run -q -- -c configs/override-eval.yaml eval --model base --suite holdout_rust
    echo
    # restore candidate serving
    start_server "$CANDIDATE_LORA" && echo "restored $CANDIDATE_NAME serving"
} > "$REPORT" 2>&1

echo "A/B eval done: $REPORT"