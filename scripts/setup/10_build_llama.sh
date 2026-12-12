#!/usr/bin/env bash
# 10_build_llama.sh — clone/update and build llama.cpp for gfx1100 (HIP),
# optionally Vulkan. Idempotent: re-running pulls and rebuilds incrementally.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

REPO="https://github.com/ggml-org/llama.cpp.git"

log "llama.cpp dir: $LLAMA_DIR"
if [[ -d "$LLAMA_DIR/.git" ]]; then
  log "updating existing clone..."
  git -C "$LLAMA_DIR" fetch --depth 1 origin main
  git -C "$LLAMA_DIR" reset --hard FETCH_HEAD
else
  log "cloning (shallow)..."
  mkdir -p "$(dirname "$LLAMA_DIR")"
  git clone --depth 1 "$REPO" "$LLAMA_DIR"
fi

build() { # $1 = build dir, rest = cmake flags
  local dir="$1"; shift
  log "configuring $dir: $*"
  cmake -B "$LLAMA_DIR/$dir" -S "$LLAMA_DIR" \
    -DCMAKE_BUILD_TYPE=Release "$@" >/dev/null
  log "building $dir (-j$LLAMA_JOBS)..."
  cmake --build "$LLAMA_DIR/$dir" -j"$LLAMA_JOBS"
}

build build -DGGML_HIP=ON -DAMDGPU_TARGETS="$GPU_TARGET" -DGGML_HIP_LTO=ON

if [[ "$BUILD_VULKAN" == "1" ]]; then
  build build-vk -DGGML_VULKAN=ON
  log "Vulkan backend built at $LLAMA_DIR/build-vk (for A/B benchmarking)"
fi

log "binaries:"
ls -1 "$LLAMA_DIR"/build/bin/llama-server "$LLAMA_DIR"/build/bin/llama-bench 2>/dev/null || true
log "done. Next: 20_download_models.sh"