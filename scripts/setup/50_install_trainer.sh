#!/usr/bin/env bash
# 50_install_trainer.sh — install ROCm PyTorch + LLaMA-Factory into a dedicated
# venv. Only needed for the QLoRA training step; the harness itself is pure
# Rust. Idempotent: re-running upgrades in place.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

VENV="$SELFED_DIR/.venv-trainer"
# Latest PyTorch ROCm wheel index. If your system ROCm is much newer (e.g.
# 10.x) and the availability check below fails, try an older index
# (rocm7.1/7.0/6.4...) — HIP runtime is usually backward compatible.
ROCm_INDEX="${ROCm_INDEX:-https://download.pytorch.org/whl/rocm7.2}"

command -v python3 >/dev/null 2>&1 || die "python3 missing"
if ! command -v uv >/dev/null 2>&1; then
  log "uv not found — installing to ~/.local/bin"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [[ ! -d "$VENV" ]]; then
  log "creating venv $VENV"
  uv venv "$VENV" --python 3.11 || uv venv "$VENV"
fi

log "installing ROCm torch ($ROCm_INDEX) + LLaMA-Factory..."
VIRTUAL_ENV="$VENV" uv pip install torch --index-url "$ROCm_INDEX"
VIRTUAL_ENV="$VENV" uv pip install "llamafactory[torch,metrics]"

log "verifying import..."
"$VENV/bin/python" -c "import torch; print('torch', torch.__version__,
'hip:', torch.version.hip); assert torch.cuda.is_available(),
'ROCm torch cannot see the GPU'" || die "torch cannot see the GPU — check ROCm install"

log "sanity: llamafactory-cli"
"$VENV/bin/llamafactory-cli" version 2>/dev/null || true

log "done. Make sure '$VENV/bin' is on PATH (or symlink llamafactory-cli):"
log "  ln -s $VENV/bin/llamafactory-cli ~/.local/bin/llamafactory-cli"