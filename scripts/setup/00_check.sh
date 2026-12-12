#!/usr/bin/env bash
# 00_check.sh — host readiness check for self-ed on a Radeon 7900 XTX box.
# Non-fatal by design: reports what is missing and what it blocks.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

FAIL=0
ok()   { echo "  [ok]   $*"; }
warn() { echo "  [warn] $*"; }
bad()  { echo "  [MISS] $*"; FAIL=1; }

echo "== Host check (target: gfx1100 / RX 7900 XTX) =="

# ROCm + GPU
if command -v rocminfo >/dev/null 2>&1; then
  # NOTE: no `grep -q` here — with pipefail, grep -q exits early and
  # SIGPIPEs rocminfo, making the pipeline fail even on a match.
  if rocminfo 2>/dev/null | grep "gfx1100" >/dev/null; then
    ok "ROCm present, gfx1100 visible"
  else
    warn "ROCm present but gfx1100 not listed (needed for HIP builds)"
  fi
else
  bad "rocminfo not found — install ROCm (blocks: 10_build_llama HIP, 50 trainer)"
fi

# KFD + render node access (needed by HIP runtime)
if [[ -e /dev/kfd ]] && ls /dev/dri/renderD* >/dev/null 2>&1; then
  ok "/dev/kfd + render node present"
elif [[ -e /dev/kfd ]]; then
  warn "/dev/kfd present but no /dev/dri/renderD* node — check render group"
else
  bad "/dev/kfd missing — amdgpu kernel module not loaded"
fi

# Toolchain
command -v cargo  >/dev/null 2>&1 && ok "cargo $(cargo --version | cut -d' ' -f2)" || bad "cargo missing (blocks: selfed build)"
command -v cmake  >/dev/null 2>&1 && ok "cmake $(cmake --version | head -1 | cut -d' ' -f3)" || bad "cmake missing (blocks: llama.cpp build)"
command -v g++    >/dev/null 2>&1 && ok "g++ present" || bad "g++ missing (blocks: llama.cpp build)"
command -v docker >/dev/null 2>&1 && (docker info >/dev/null 2>&1 && ok "docker daemon running" || warn "docker installed but daemon not running (blocks: sandboxed verification)") || warn "docker missing — verifier will fall back to native (dev only)"
command -v rustc  >/dev/null 2>&1 && ok "rustc $(rustc --version | cut -d' ' -f2)" || true
command -v hf     >/dev/null 2>&1 && ok "hf CLI present (model downloads)" || warn "hf CLI missing — will fall back to curl downloads"

# Disk
FREE_GB=$(df -BG --output=avail "$MODELS_DIR" 2>/dev/null | tail -1 | tr -dc '0-9' || echo 0)
mkdir -p "$MODELS_DIR" 2>/dev/null
FREE_GB=$(df -BG --output=avail "$MODELS_DIR" 2>/dev/null | tail -1 | tr -dc '0-9' || echo 0)
if [[ "${FREE_GB:-0}" -ge 100 ]]; then
  ok "disk: ${FREE_GB}GB free on $MODELS_DIR"
elif [[ "${FREE_GB:-0}" -ge 50 ]]; then
  warn "disk: ${FREE_GB}GB free — tight; full setup wants ~100GB"
else
  bad "disk: ${FREE_GB}GB free — need at least 50GB"
fi

# Network
if curl -sI -m 10 https://huggingface.co >/dev/null 2>&1; then
  ok "network: huggingface.co reachable"
else
  warn "network: huggingface.co not reachable (model downloads will fail)"
fi

echo
if [[ $FAIL -eq 0 ]]; then
  echo "Result: READY (warnings above are non-blocking)"
else
  echo "Result: NOT READY — install the missing pieces marked [MISS]"
  exit 1
fi