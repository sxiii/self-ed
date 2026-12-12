#!/usr/bin/env bash
# 40_seed.sh — build selfed (if needed) and import seed + Exercism tasks.
# Idempotent: Exercism import skips already-imported exercises.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

BIN="$SELFED_DIR/target/release/selfed"
if [[ ! -x "$BIN" ]]; then
  log "building selfed (release)..."
  (cd "$SELFED_DIR" && cargo build --release)
fi

log "seeding tasks (Exercism import verifies ~100 exercises; takes minutes)..."
"$BIN" seed --exercism
log "current state:"
"$BIN" report