# Runbook — target machine (Radeon 7900 XTX, ROCm)

This repo was developed on a different box; everything below targets the
XTX host.

## 0. Host prerequisites

- Linux + ROCm (6.1+ recommended; check `rocminfo` sees gfx1100).
- **Disk**: plan ≥ 150 GB free (`models/`, HF cache, checkpoints, docker
  images). Check with `df -h` before the first run.
- Docker (for the Rust verifier sandbox).
- Python 3.11+ and `uv`.

## 1. Install

```bash
uv sync                      # installs selfed + deps
# ROCm pytorch (pick the combo matching your ROCm version):
uv pip install torch --index-url https://download.pytorch.org/whl/rocm6.1
# LLaMA-Factory (trainer):
uv pip install "llamafactory[torch,metrics]"
```

## 2. llama.cpp (inference engine)

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100
cmake --build build --config Release -j
```

Smoke test:

```bash
./build/bin/llama-server -m models/qwen2.5-coder-7b-instruct-q4_k_m.gguf \
  --port 8081 -c 8192 --flash-attn on
curl -s localhost:8081/v1/chat/completions -d '{"messages":[{"role":"user","content":"hi"}]}'
```

Recommended starters (all fit 24 GB with LoRA training headroom in 4-bit):
- Solver/candidate: `Qwen2.5-Coder-7B-Instruct` Q4_K_M (GGUF) + base safetensors
  copy for QLoRA (HF repo of the same model).
- Speed-track student: `Qwen2.5-Coder-1.5B` / `3B`.

## 3. Configure

Copy `configs/default.yaml`, set:
- `engine.url` → your llama-server
- `llm_api.*` → free-tier keys (Gemini/Groq/OpenRouter), any subset
- `trainer.base_model_hf` → path to safetensors base for QLoRA
- `gate.speed.target_tok_s` → your deployment bar

`.env`: `GEMINI_API_KEY=`, `GROQ_API_KEY=`, `OPENROUTER_API_KEY=`,
`NTFY_TOPIC=` (optional notifications).

## 4. Seed & first eval

```bash
uv run selfed seed            # pull Exercism/HumanEval seeds into SQLite
uv run selfed eval --role incumbent   # baseline numbers on holdout
```

## 5. Run the loop

```bash
uv run selfed loop --time-budget 6h      # one supervised session
# or fully automatic:
systemctl --user enable --now selfed-loop.timer
```

Daily: check the ntfy notification / `uv run selfed report`.

## 6. Training (automatic or manual)

The loop triggers `selfed train` every `train_every_iters`. Manual:

```bash
uv run selfed build-dataset --out runs/ds_v3.jsonl
uv run selfed train --config configs/training/qlora_7900xtx.yaml \
  --dataset runs/ds_v3.jsonl
uv run selfed gate --candidate runs/adapters_v3
```

Known ROCm quirks to pin down once and record here:
- `bitsandbytes` needs the ROCm build; verify `python -c "import bitsandbytes"`
  passes before trusting QLoRA configs.
- If NF4 OOMs: reduce `max_seq_length` to 2048, `per_device_train_batch_size`
  to 1, raise `gradient_accumulation_steps`.
- Keep `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` in the train env.

## 7. Rollback

Every checkpoint is registered; never delete in place:

```bash
uv run selfed promote <version_id>   # re-point `current`
```