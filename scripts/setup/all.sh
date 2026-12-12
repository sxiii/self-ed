#!/usr/bin/env bash
# all.sh — run the full setup pipeline (idempotent; safe to re-run).
#
# Usage:
#   scripts/setup/all.sh              # check + llama.cpp + models + sandbox + seed
#   scripts/setup/all.sh --trainer    # ... plus ROCm torch + LLaMA-Factory
#   scripts/setup/all.sh --student    # also download the 3B student GGUF
#   scripts/setup/all.sh --hf-base    # also download the safetensors QLoRA base
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

WITH_TRAINER=0
export DOWNLOAD_STUDENT=0 DOWNLOAD_HF_BASE=0
for arg in "$@"; do
  case "$arg" in
    --trainer) WITH_TRAINER=1 ;;
    --student) export DOWNLOAD_STUDENT=1 ;;
    --hf-base) export DOWNLOAD_HF_BASE=1 ;;
    --help|-h) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "unknown flag: $arg"; exit 1 ;;
  esac
done

./00_check.sh
./10_build_llama.sh
./20_download_models.sh
./30_build_sandbox.sh
./40_seed.sh
[[ $WITH_TRAINER -eq 1 ]] && ./50_install_trainer.sh

echo
echo "== Setup complete =="
echo "Start inference:  scripts/run_server.sh"
echo "Then:             ./target/release/selfed eval --suite holdout_rust"
echo "Autonomous loop:  ./target/release/selfed loop --time-budget 6h"