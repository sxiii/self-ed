# self-ed

Self-improving training harness for small models, targeted at a single
Radeon 7900 XTX (24 GB, ROCm). Primary goal domain: **Rust code generation**;
secondary goal: keep inference fast enough for interactive use (the speed
track — see below).

The loop runs autonomously: generate tasks → solve with the current model →
verify automatically → curate successful trajectories → periodically QLoRA
fine-tune → gate the candidate against the incumbent → adopt or roll back.
A human reviews daily/weekly reports; no manual step is required to advance.

## Key design decisions

- **Verifier-first**: a task only enters the pool if `cargo test` (in a
  sandboxed container) passes on its reference solution. No executable
  verifier → no task. This is the main defense against self-reinforcing noise.
- **Speed is not a training outcome.** 400–500 tok/s on a 7900 XTX is a
  function of model size + quantization + runtime, not of fine-tuning data.
  The harness therefore tracks a *speed track*: distill verified trajectories
  from a 7–8B teacher into a 1.5–3B student, quantize, and benchmark. The
  eval gate rejects candidates that are smarter but too slow.
- **Replay + gating** against catastrophic forgetting (the SEAL lesson):
  every training set mixes ~40% historical examples, and a checkpoint is only
  promoted if it improves the holdout without regressing the legacy suite.
- **MVP ordering** (per the bootstrap plan): seeds + eval harness + logging +
  first hand-vetted LoRA run come *before* enabling model-generated tasks.

## Docs

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — full design, loop diagram,
  gate policy, speed track rationale, honest limitations.
- [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) — free task sources (Exercism,
  HumanEval, CRUXEval, docs) with licenses, and free LLM API tiers.
- [docs/RUNBOOK.md](docs/RUNBOOK.md) — setup on the XTX host, ROCm/llama.cpp
  build, QLoRA config, scheduling, rollback.

## Quick start (on the XTX machine)

```bash
uv sync
docker build -t rust:1-sandbox -f scripts/sandbox.Dockerfile scripts/

# seed tasks + baseline eval (needs llama-server running; see RUNBOOK)
uv run selfed seed
uv run selfed eval --suite holdout_rust

# autonomous loop
uv run selfed loop --time-budget 6h
# or fully automatic:
cp systemd/*.timer systemd/*.service ~/.config/systemd/user/
systemctl --user enable --now selfed-loop.timer
```

## CLI

| command | purpose |
|---|---|
| `selfed seed` | import built-in + Exercism seed/holdout tasks |
| `selfed eval --suite holdout_rust\|legacy\|speed` | measure current model |
| `selfed loop` | run the autonomous loop (generate→solve→verify→[train→gate]) |
| `selfed curate` / `selfed train` / `selfed gate --candidate m_vN` | manual phase runs |
| `selfed promote m_vN` | roll forward/back between registered versions |
| `selfed report` / `selfed status` | state summary / engine health |

## Status

- [x] Architecture, state store (SQLite), task schema
- [x] Solver + structured response contract
- [x] Rust `cargo_test` verifier (Docker sandbox: no network, read-only,
      tmpfs, mem/cpu/time limits) + exact-match + doc-QA verifiers
- [x] Curator (MinHash dedup, pass-rate filtering, domain quotas, replay mix)
- [x] Eval harness + adoption gate + version registry
- [x] Trainer integration (LLaMA-Factory QLoRA config for 24 GB ROCm)
- [x] Free-tier task generation (Gemini/Groq/OpenRouter) with
      verifier-first admission
- [x] Built-in seed tasks (8 Rust exercises, all verified against references)
- [ ] Exercism per-exercise test import (API hook stubbed; needs v3-cloud fetch)
- [ ] End-to-end run on the XTX host (this repo was scaffolded elsewhere)
- [ ] Distillation pipeline for the speed track (3B student)

## Hardware note

Developed on a machine without the target GPU. Everything GPU-dependent
(inference, QLoRA, speed benchmarks) is unverified until a first run on the
7900 XTX host; the runbook lists what to check first.