#!/usr/bin/env bash
# 20_download_models.sh — download GGUF models (and optionally the safetensors
# QLoRA base) from HuggingFace. Idempotent: skips files already present.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

mkdir -p "$MODELS_DIR"

# $1 = repo, $2 = filename, $3 = optional subdir
download() {
  local repo="$1" file="$2" sub="${3:-}"
  local dest="$MODELS_DIR/${sub:+$sub/}$file"
  if [[ -s "$dest" ]]; then
    log "already present: $dest ($(du -h "$dest" | cut -f1))"
    return
  fi
  local url="https://huggingface.co/$repo/resolve/main/$file"
  log "downloading $repo/$file -> $dest"
  if command -v hf >/dev/null 2>&1; then
    hf download "$repo" "$file" --local-dir "$MODELS_DIR/${sub:-.}" || {
      log "hf CLI failed, falling back to curl"; curl -L -C - -o "$dest" "$url"; }
  else
    curl -L -C - --retry 3 -o "$dest" "$url"
  fi
  log "done: $(du -h "$dest" | cut -f1)"
}

# Solver/candidate GGUF (required)
download "$GGUF_REPO" "$GGUF_FILE"

# Speed-track student GGUF (optional)
if [[ "${DOWNLOAD_STUDENT:-0}" == "1" ]]; then
  download "$STUDENT_GGUF_REPO" "$STUDENT_GGUF_FILE" student
fi

# QLoRA safetensors base (optional; big — only for the training step)
if [[ "${DOWNLOAD_HF_BASE:-0}" == "1" ]]; then
  log "downloading safetensors base $HF_BASE_REPO (large; use hf CLI):"
  if command -v hf >/dev/null 2>&1; then
    hf download "$HF_BASE_REPO" --local-dir "$MODELS_DIR/base-hf"
  else
    die "hf CLI required for full safetensors repo download (pip install huggingface_hub)"
  fi
fi

log "models in $MODELS_DIR:"
du -sh "$MODELS_DIR"/* 2>/dev/null || true
log "done. Next: 30_build_sandbox.sh (or run_server.sh to start inference)"