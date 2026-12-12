#!/usr/bin/env bash
# update.sh — update self-ed and (optionally) llama.cpp. Safe to re-run.
#
# Usage:
#   scripts/update.sh              # self-ed only (git pull + release build + tests)
#   scripts/update.sh --llama      # also update + rebuild llama.cpp
#   scripts/update.sh --sandbox    # also rebuild the docker sandbox image
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/setup/env.sh"

cd "$SELFED_DIR"

log "updating self-ed..."
git pull --ff-only
log "building release..."
cargo build --release
log "running tests..."
cargo test

if [[ "${1:-}" == "--llama" || "${2:-}" == "--llama" ]]; then
  scripts/setup/10_build_llama.sh
fi
if [[ "${1:-}" == "--sandbox" || "${2:-}" == "--sandbox" ]]; then
  scripts/setup/30_build_sandbox.sh
fi

log "done. Current model: $(./target/release/selfed report 2>/dev/null | grep 'current model' || true)"