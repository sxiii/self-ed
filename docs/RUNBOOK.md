# Runbook — target machine (Radeon 7900 XTX, ROCm)

This repo was developed on a different box; everything below targets the
XTX host.

## Fast path: setup scripts

All setup steps are idempotent scripts under `scripts/` — safe to re-run for
updates or fresh machines:

```bash
scripts/setup/00_check.sh        # host readiness report (ROCm, disk, docker...)
scripts/setup/all.sh             # full pipeline: check -> llama.cpp -> models
                                 #   -> sandbox image -> seed tasks
scripts/setup/all.sh --trainer   # + ROCm torch + LLaMA-Factory (training step)
scripts/setup/all.sh --student --hf-base   # + 4B student & safetensors base
scripts/run_server.sh            # start llama-server (recommended flags)
scripts/run_server.sh --vulkan   # Vulkan backend for A/B
scripts/update.sh [--llama] [--sandbox]    # update self-ed / llama.cpp / image
```

Config: `scripts/setup/env.sh` (models, paths, GPU target); override locally
via `scripts/setup/env.local.sh` (gitignored).

Manual instructions for each step follow, if you prefer doing it by hand.

## 0. Host prerequisites

- Linux + ROCm (6.1+ recommended; check `rocminfo` sees gfx1100).
- **Disk**: plan ≥ 150 GB free (`models/`, HF cache, checkpoints, docker
  images). Check with `df -h` before the first run.
- Docker (for the Rust verifier sandbox).
- Python 3.11+ and `uv`.

## 1. Install

```bash
cargo build --release          # single binary, no Python needed
# ROCm pytorch + LLaMA-Factory are needed ONLY for the training step:
uv pip install torch --index-url https://download.pytorch.org/whl/rocm7.2
uv pip install "llamafactory[torch,metrics]"
```

Pick the wheel index matching (or just below) your system ROCm; verify with
`python -c "import torch; print(torch.cuda.is_available())"`. Or just run
`scripts/setup/50_install_trainer.sh`, which handles the venv and the check.

The harness itself is pure Rust; Python exists on the box solely as the
external `llamafactory-cli` training tool (like docker and llama.cpp).

## 2. llama.cpp (inference engine)

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 \
  -DCMAKE_BUILD_TYPE=Release -DGGML_HIP_LTO=ON
cmake --build build --config Release -j
```

**Backend choice on gfx1100 (7900 XTX):** the historic "ROCm slower than
Vulkan" regression (ggml-org/llama.cpp#20934, caused by `617db24`) was fixed
in March 2026 — use recent mainline. RDNA3 Vulkan decode can still compete or
win, so build a second binary with `-DGGML_VULKAN=ON` and pick by numbers:

```bash
cmake -B build-vk -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
./build/bin/llama-bench -m model.gguf   # run on both, compare tg vs pp
```

Recommended runtime flags (both backends):

```bash
llama-server -m model.gguf --port 18095 -c 32768 -ngl 999 \
  --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0
```

**Optional later:** `SelfRef/llama.cpp-rdna` fork adds ROCmFPx weight formats
(`Q4_0_ROCMFP4` etc.) that stock llama.cpp cannot load — ~33-38% faster decode
for 27B-class models on this card at ~2.4 GB less VRAM (+~4% perplexity).
The harness talks plain HTTP to the engine, so swapping builds costs nothing,
but verify LoRA hot-swap (`--lora`) support in any fork before switching.

Smoke test:

```bash
./build/bin/llama-server -m models/qwen2.5-coder-7b-instruct-q4_k_m.gguf \
  --port 18095 -c 32768 -ngl 999 --flash-attn on \
  --cache-type-k q8_0 --cache-type-v q8_0
curl -s localhost:18095/v1/chat/completions -d '{"messages":[{"role":"user","content":"hi"}]}'
```

### Teacher / student split (MAD-Engine)

The XTX (24 GB) is fully occupied by MAD-Engine serving Qwen4-35B-A3B
(~300 tok/s, port 18090). The small student does not fit alongside it, so run
the student on a second device — e.g. a laptop with an RTX 3070 Mobile 8 GB:
Qwen3-4B-Instruct-2507 IQ4_XS (~2.3 GB) + 32K KV q8 (~1.5 GB) fits easily.

In `configs/default.yaml` (or the host override):

```yaml
engine:                      # student, on the laptop
  url: http://<laptop-lan-ip>:18095
teacher:                     # MAD-Engine on the XTX, same host as harness
  enabled: true
  url: http://127.0.0.1:18090
```

The generator uses the teacher first (external APIs remain the fallback).
Check both endpoints with `selfed status`.

**ASUS ROG Strix G15 (G713QR) student-host gotcha:** the EC can cap the dGPU
at 30 W (SM stuck ~210 MHz, ~12 tok/s; `nvidia-smi` shows `SW Power Cap:
Active`, and `-pl` is rejected). Fix: press **Fn+F5** until the GPU mode is
Performance (fans/lights cycle through Silent/Performance/Turbo), enable
`nvidia-powerd`, and keep `powerprofilesctl` on `performance`. After the fix
the same student runs ~80 tok/s on the 3070 Mobile. Vulkan backend is
sufficient on this laptop (no CUDA toolkit needed); llama.cpp was built with
`-DGGML_VULKAN=ON` against a locally installed SPIRV-Headers.

Recommended starters:
- Student: `Qwen3-4B-Instruct-2507` IQ4_XS (GGUF, laptop) + base safetensors
  `Qwen/Qwen3-4B-Instruct-2507` for QLoRA (template `qwen3` in LLaMA-Factory).
- Teacher: MAD-Engine + Qwen4-35B-A3B (see section above).
- Legacy (pre-MAD): `Qwen2.5-Coder-7B-Instruct` Q4_K_M solver on the XTX.

## 3. Configure

Copy `configs/default.yaml`, set:
- `engine.url` → your llama-server
- `llm_api.*` → free-tier keys (Gemini/Groq/OpenRouter), any subset
- `trainer.base_model_hf` → path to safetensors base for QLoRA
- `gate.speed.target_tok_s` → your deployment bar

API keys: put them in a `.env` file at the repo root (gitignored; loaded
automatically at startup, existing env vars win):

```
GEMINI_API_KEY=
GROQ_API_KEY=
OPENROUTER_API_KEY=
NTFY_TOPIC=          # optional notifications
```

Keys are optional: without them the loop simply skips external task
generation and works on the seeded tasks.

## 4. Seed & first eval

```bash
./target/release/selfed seed --exercism   # built-ins + Exercism track (~96 tasks)
./target/release/selfed eval --suite holdout_rust   # baseline numbers
```

Note: `seed --exercism` runs each exercise's reference through the verifier
before admitting it — expect a few minutes on first run (compiles ~100 small
projects). Rejected exercises are logged; re-running is idempotent.

## 5. Run the loop

```bash
./target/release/selfed loop --time-budget 6h   # one supervised session
# or fully automatic:
cp systemd/*.timer systemd/*.service ~/.config/systemd/user/
# adjust WorkingDirectory/ExecStart in selfed-loop.service if your repo
# path differs from ~/projects/self-ed
systemctl --user enable --now selfed-loop.timer
```

Daily: check the ntfy notification / `./target/release/selfed report`.

## 6. Training (automatic or manual)

The loop triggers `selfed train` every `train_every_iters`. Manual:

```bash
./target/release/selfed train                      # curate + dataset + QLoRA
./target/release/selfed gate --candidate m_vN      # adopt or reject
```

Verification backend: `verification.backend` is `auto` (docker if available,
else native). On this host keep it on docker — `native` is an unsandboxed dev
fallback only. Exercises with crates.io dependencies fail admission inside the
no-network sandbox; either vendor deps into the sandbox image or accept the
skips (logged).

Known ROCm quirks to pin down once and record here:
- `bitsandbytes` needs the ROCm build; verify `python -c "import bitsandbytes"`
  passes before trusting QLoRA configs.
- If NF4 OOMs: reduce `max_seq_length` to 2048, `per_device_train_batch_size`
  to 1, raise `gradient_accumulation_steps`.
- Keep `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` in the train env.

## 7. Rollback

Every checkpoint is registered; never delete in place:

```bash
./target/release/selfed promote m_vN   # re-point `current`
```