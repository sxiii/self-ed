# self-ed

Self-improving training harness for small models, written in **pure Rust**
(one binary, no Python), targeted at a single Radeon 7900 XTX (24 GB, ROCm).
Primary goal domain: **Rust code generation**; secondary goal: keep inference
fast enough for interactive use (the speed track — see below).

The loop runs autonomously: generate tasks → solve with the current model →
verify automatically → curate successful trajectories → periodically QLoRA
fine-tune → gate the candidate against the incumbent → adopt or roll back.
A human reviews daily/weekly reports; no manual step is required to advance.

## Key design decisions

- **Pure Rust harness.** Store (SQLite), inference client, solver, sandboxed
  verifier, generator, curator, eval, gate, orchestrator, CLI — all in one
  `selfed` binary. The only non-Rust dependency is the *external* training
  tool (`llamafactory-cli`, shelled out to) and llama.cpp for inference —
  same status as docker: a pinned external utility, not the project language.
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
- **MVP ordering**: seeds + eval harness + logging + first hand-vetted LoRA
  run come *before* enabling model-generated tasks.

## Docs

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — full design, loop diagram,
  gate policy, speed track rationale, honest limitations.
- [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) — free task sources (Exercism,
  HumanEval, CRUXEval, docs) with licenses, and free LLM API tiers.
- [docs/RUNBOOK.md](docs/RUNBOOK.md) — setup on the XTX host, ROCm/llama.cpp
  build, QLoRA config, scheduling, rollback.

## Quick start (on the XTX machine)

```bash
# one-shot (idempotent; see docs/RUNBOOK.md for manual steps):
scripts/setup/all.sh --trainer

# or manually:
cargo build --release
scripts/setup/30_build_sandbox.sh
scripts/setup/20_download_models.sh
scripts/run_server.sh                      # in one terminal
./target/release/selfed seed --exercism
./target/release/selfed eval --suite holdout_rust
./target/release/selfed loop --time-budget 6h
```

Fully automatic scheduling (daily):

```bash
cp systemd/*.timer systemd/*.service ~/.config/systemd/user/
systemctl --user enable --now selfed-loop.timer
```

## CLI

| command | purpose |
|---|---|
| `selfed seed [--exercism]` | import built-in seeds (+ Exercism track, verifier-first) |
| `selfed eval --suite holdout_rust\|legacy\|speed` | measure current model |
| `selfed loop [--time-budget S]` | run the autonomous loop |
| `selfed curate` / `selfed dataset` / `selfed train` / `selfed gate --candidate m_vN` | manual phase runs |
| `selfed register --version m_vN --path ...` | register an external checkpoint |
| `selfed promote m_vN` | roll forward/back between registered versions |
| `selfed mock-server [--port P] [--pass-rate R]` | fake model for GPU-free dry-runs |
| `selfed report` / `selfed status` | state summary / engine health |

## Layout

```
src/
├── main.rs        # CLI (clap)
├── config.rs      # YAML config + deep merge
├── store.rs       # SQLite state (tasks, trajectories, versions, evals)
├── engine.rs      # llama-server client (OpenAI-compatible)
├── solver.rs      # N-sample solving, structured response contract
├── verifier.rs    # cargo_test (docker sandbox) / exact_match / doc_qa
├── generator.rs   # free-tier task generation, verifier-first admission
├── curator.rs     # MinHash dedup, filtering, quotas, replay, dataset build
├── eval.rs        # holdout / legacy / speed suites
├── gate.rs        # adopt/reject policy
├── trainer.rs     # LLaMA-Factory subprocess (QLoRA) launcher
├── loop_runner.rs # autonomous orchestrator
├── notify.rs      # ntfy notifications
└── seed.rs        # built-in verified seed tasks
```

## Status

- [x] Pure-Rust harness: store, engine, solver, verifier, generator,
      curator, eval, gate, trainer integration, loop, CLI
- [x] Rust `cargo_test` verifier (Docker sandbox: no network, read-only,
      tmpfs, mem/cpu/time limits) + exact-match + doc-QA verifiers
- [x] Curator (MinHash dedup, pass-rate filtering, domain quotas, replay mix)
- [x] Eval harness + adoption gate + version registry
- [x] Trainer integration (LLaMA-Factory QLoRA config for 24 GB ROCm)
- [x] Free-tier task generation (Gemini/Groq/OpenRouter) with
      verifier-first admission
- [x] Built-in seed tasks (8 Rust exercises, all verified against references)
- [x] Exercism Rust track import (96/106 exercises admitted via verifier-first
      admission; verified end-to-end in a GPU-free dry-run)
- [x] Unit tests (`cargo test`) + CI (build/clippy/fmt/test/smoke)
- [x] Mock inference server for full-loop dry-runs without a GPU
- [x] Native (unsandboxed) verification backend for dev machines without
      docker; production must use docker
- [ ] End-to-end run on the XTX host (this repo was scaffolded elsewhere)
- [ ] `candle` training backend (pure-Rust bf16 LoRA for the ≤3B student;
      `trainer.backend` config slot reserved)
- [ ] Distillation pipeline for the speed track (3B student)

## Hardware note & dry-run status

Developed and dry-run on a machine without the target GPU. The full data
pipeline (seed -> solve -> verify -> curate -> dataset -> eval -> gate) was
exercised end-to-end against the mock server with real `cargo test`
verification (104 tasks, 200 trajectories, 35 curated, dataset built, gate
verdicts produced). Everything GPU-dependent (real inference, QLoRA training,
speed benchmarks) is unverified until a first run on the 7900 XTX host; the
runbook lists what to check first.