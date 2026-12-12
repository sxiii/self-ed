# Shared setup configuration for self-ed scripts.
# Override any variable via environment or scripts/setup/env.local.sh
# (env.local.sh is gitignored).

# Repo root (two levels up from scripts/setup/)
SELFED_DIR="${SELFED_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"

# Where llama.cpp lives and models are stored
LLAMA_DIR="${LLAMA_DIR:-$HOME/projects/llama.cpp}"
MODELS_DIR="${MODELS_DIR:-$SELFED_DIR/models}"

# --- Models (HuggingFace) ---------------------------------------------------
# Legacy solver/candidate GGUF (XTX-hosted, pre-MAD-Engine setup; optional now
# that the teacher is MAD-Engine + Qwen4-35B-A3B)
GGUF_REPO="${GGUF_REPO:-Qwen/Qwen2.5-Coder-7B-Instruct-GGUF}"
GGUF_FILE="${GGUF_FILE:-qwen2.5-coder-7b-instruct-q4_k_m.gguf}"

# Student: Qwen3-4B-Instruct-2507 IQ4_XS (2.3 GB) — served on the laptop
# (RTX 3070 Mobile 8 GB) with 32K KV q8 while the XTX runs the teacher.
STUDENT_GGUF_REPO="${STUDENT_GGUF_REPO:-unsloth/Qwen3-4B-Instruct-2507-GGUF}"
STUDENT_GGUF_FILE="${STUDENT_GGUF_FILE:-Qwen3-4B-Instruct-2507-IQ4_XS.gguf}"

# QLoRA base in safetensors — must match the student family (Qwen3)
HF_BASE_REPO="${HF_BASE_REPO:-Qwen/Qwen3-4B-Instruct-2507}"

# --- llama.cpp build ---------------------------------------------------------
GPU_TARGET="${GPU_TARGET:-gfx1100}"          # 7900 XTX
BUILD_VULKAN="${BUILD_VULKAN:-0}"            # 1 = also build Vulkan backend for A/B
LLAMA_JOBS="${LLAMA_JOBS:-$(nproc)}"

# --- Server ------------------------------------------------------------------
PORT="${PORT:-18095}"
CTX="${CTX:-32768}"
NGL="${NGL:-999}"

# Load local overrides if present
if [[ -f "$(dirname "${BASH_SOURCE[0]}")/env.local.sh" ]]; then
  # shellcheck disable=SC1091
  source "$(dirname "${BASH_SOURCE[0]}")/env.local.sh"
fi

log()  { echo "[$(date +%H:%M:%S)] $*"; }
die()  { echo "ERROR: $*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "required command not found: $1"; }