#!/usr/bin/env bash
# run_server.sh — start llama-server with the recommended gfx1100 flags.
#
# Usage:
#   scripts/run_server.sh                     # ROCm backend, default model
#   scripts/run_server.sh --vulkan            # Vulkan backend (A/B)
#   scripts/run_server.sh --lora PATH         # serve with a LoRA adapter
#   scripts/run_server.sh --model PATH        # explicit GGUF path
#   scripts/run_server.sh --port 18095 --ctx 32768
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/setup/env.sh"

BACKEND="rocm"
LORA=""
MODEL="$MODELS_DIR/$GGUF_FILE"
PORT="${PORT}"
CTX="${CTX}"
NGL="${NGL}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --vulkan) BACKEND="vulkan"; shift ;;
    --rocm)   BACKEND="rocm"; shift ;;
    --lora)   LORA="$2"; shift 2 ;;
    --model)  MODEL="$2"; shift 2 ;;
    --port)   PORT="$2"; shift 2 ;;
    --ctx)    CTX="$2"; shift 2 ;;
    *) echo "unknown arg: $1"; exit 1 ;;
  esac
done

if [[ "$BACKEND" == "vulkan" ]]; then
  BIN="$LLAMA_DIR/build-vk/bin/llama-server"
  [[ -x "$BIN" ]] || { echo "Vulkan build missing — run: BUILD_VULKAN=1 scripts/setup/10_build_llama.sh"; exit 1; }
else
  BIN="$LLAMA_DIR/build/bin/llama-server"
  [[ -x "$BIN" ]] || { echo "HIP build missing — run scripts/setup/10_build_llama.sh"; exit 1; }
fi
[[ -f "$MODEL" ]] || { echo "model not found: $MODEL (run scripts/setup/20_download_models.sh)"; exit 1; }

ARGS=( -m "$MODEL" --port "$PORT" -c "$CTX" -ngl "$NGL"
       --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0
       --host 127.0.0.1 )
[[ -n "$LORA" ]] && ARGS+=( --lora "$LORA" )

log "starting: $BIN ${ARGS[*]}"
exec "$BIN" "${ARGS[@]}"