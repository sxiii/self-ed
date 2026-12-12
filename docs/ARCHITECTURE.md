# Architecture

`self-ed` is a self-improving training harness for small models. It runs an
autonomous loop: generate tasks → solve with the current model → verify
automatically → curate successful trajectories → periodically fine-tune →
gate the new checkpoint against the old one. A human reviews results
once a day/week via reports and notifications; nothing in the loop requires
manual intervention to advance.

Primary goal domain: **Rust code generation**. Secondary: Rust documentation
Q&A, Linux admin, math — used as replay/generalization coverage.

Secondary goal: keep inference fast on a single Radeon 7900 XTX (24 GB,
ROCm). See "Speed track" below — it is a separate mechanism from training.

## Loop overview

```
                ┌──────────────────────────────────────────────────┐
                │                  orchestrator                     │
                │        (selfed loop; systemd timer / cron)        │
                └──────────────────────────────────────────────────┘
                   │           │            │           │
     ┌─────────────▼──┐  ┌─────▼─────┐  ┌───▼──────┐  ┌─▼───────────┐
     │ TaskGenerator  │  │  Solver   │  │ Verifier │  │   Curator    │
     │ seeds + free   │─▶│ current   │─▶│ cargo    │─▶│ dedup, filter│
     │ LLM APIs       │  │ model     │  │ test,    │  │ replay mix,  │
     │ (STaR-style    │  │ N samples │  │ exact-   │  │ difficulty   │
     │  rationales)   │  │ /task     │  │ match,   │  │ balancing    │
     └────────────────┘  └───────────┘  │ judge    │  └──────┬───────┘
                                        └──────────┘         │ every K iters
                                                             ▼
┌───────────────┐    ┌────────────────┐    ┌────────────────────────────┐
│  Evaluation   │◀───│    Trainer     │◀───│  Dataset builder            │
│  Gate         │    │ QLoRA (ROCm)   │    │ new + replay, ShareGPT jsonl│
│ adopt/rollback│    │ LLaMA-Factory  │    └────────────────────────────┘
└───────┬───────┘    └────────────────┘
        │ report + notification (ntfy / log)
        ▼
   version registry (SQLite: models, adapters, metrics, tasks, trajectories)
```

## Components

### 1. Model engine (inference)

Single backend abstraction: `llama-server` (llama.cpp, ROCm/HIP build)
exposing an OpenAI-compatible HTTP API. One server process serves the
solver, generator-assist, judge and eval roles with different system prompts.
This keeps VRAM usage predictable: exactly one model resident at a time.

- Model = a base GGUF **plus** an optional LoRA adapter (hot-swapped by
  restarting llama-server with `--lora`).
- All engine calls are logged to SQLite with prompt, completion, params,
  latency, and tok/s.

### 2. Task generator

Three provenance tiers, mixed by the curator:

1. **Seeds** — hand-checked tasks and public datasets (see DATA_SOURCES.md):
   Exercism Rust track exercises (problem + canonical tests), doc-based QA
   built from `rust-lang` docs pages. Highest quality, used for the eval set
   and as bootstrap training data.
2. **Free external LLM APIs** — task generation and mutation via free tiers
   (Google AI Studio / Gemini free tier, Groq free tier, OpenRouter `:free`
   models). The API proposes tasks; **a task is only admitted if its verifier
   actually runs** (see below).
3. **Self-generated (STaR-style)** — the current model attempts existing
   tasks with rationales; only trajectories that pass verification feed back
   in. This is the SEAL/STaR-safe core: the model bootstraps only from
   *verified* successes.

Task schema (SQLite `tasks` table):

```json
{
  "id": "tsk_000123",
  "domain": "rust_code | rust_docs | linux | math",
  "difficulty": 1,
  "provenance": "exercism | llm_api | self | seed",
  "prompt": "...",
  "verifier": {
    "kind": "cargo_test | exact_match | reference_llm | doc_qa",
    "tests": ["..."],          // for cargo_test: tests/ files or expected stdout
    "reference": "...",        // for exact_match / reference_llm
    "timeout_s": 60
  },
  "eval_split": "holdout | train | null"
}
```

**Verifier-first admission rule:** no task enters the pool unless its
verifier executes successfully on the reference solution. This is the single
most important guard against self-reinforcing noise.

### 3. Solver

The current candidate model answers each task `n_samples` times
(temperature ~0.7) with a structured response contract:

```xml
<rationale>...</rationale>
<code>```rust ... ```</code>
```

Failures (including non-parseable output) are recorded too — they become
negative data for the gate's error analysis, never training data.

### 4. Verifier (the critical link)

Ordered by strength; every domain has at least one *executable* verifier:

- **`cargo_test`** (Rust code): solution is placed in a cargo project,
  tests are compiled and run inside a Docker sandbox: `--network none`,
  read-only rootfs, tmpfs workdir, CPU/memory/time limits, no `--privileged`.
  Clippy is run as a soft quality signal (warnings don't fail, but are stored).
- **`exact_match`**: normalized string/number compare for math and short QA.
- **`doc_qa`**: answer must cite/contain the expected API facts extracted
  from the docs page the task was built from.
- **`reference_llm`** (weakest, opt-in): a free-tier API model judges
  against a reference solution with a rubric. Trajectories verified *only*
  this way are down-weighted and never used for the eval gate.

A task is marked solved iff at least one sample passes; the best passing
sample (fewest tokens, clean rationale, zero clippy warnings preferred) is
the one the curator keeps.

### 5. Data curator

- **Dedup**: MinHash over token shingles (Jaccard ≥ 0.8 → duplicate).
- **Filter**: drop tasks solved by *all* N samples at temp 0.7 too easily
  (no learning signal) or failed by all (likely broken task); keep
  partially-solved tasks with weight ∝ pass rate (STaR filtering).
- **Balance**: per-domain caps so Rust code doesn't drown everything;
  hard examples that were solved after retries get upscaled.
- **Replay**: training pool = `replay_ratio` (default 0.4) sampled from the
  historical best-trajectory store + the rest newly curated. This directly
  addresses catastrophic forgetting (the SEAL lesson).

### 6. Trainer

- Backend: **LLaMA-Factory** (QLoRA, 4-bit NF4 + bfloat16, ROCm torch build),
  invoked as an external subprocess (`llamafactory-cli train`). The harness
  is pure Rust; Python exists on the host only as this pinned external tool.
  A pure-Rust `candle` backend (bf16 LoRA, for the ≤3B student) is a
  reserved config slot (`trainer.backend`).
- Target: 7–8B class models fit 4-bit QLoRA on 24 GB with seq len 2048–4096
  at conservative batch/grad-accum. Configs live in `configs/training/`.
- Cadence: training triggers every `train_every_iters` orchestrator
  iterations (not every iteration — iterations are inference-heavy).
- Output: LoRA adapters + merged GGUF candidates, registered in SQLite with
  training metadata (dataset hash, hyperparams, wall time).

### 7. Evaluation gate

Fixed, frozen eval sets (never retrained on):

- `holdout_rust`: held-out Exercism exercises + seeded problems, verified by
  `cargo test`. Metric: **pass@1** and **pass@n/ n**.
- `legacy_suite`: old holdout examples + replay-era QA, regression checks.
- `speed`: llama-server tok/s benchmark at fixed quant/context on the target
  GPU (decode tok/s, prompt tok/s, peak VRAM).

Adoption policy for candidate C vs incumbent I:

```
adopt C iff:
  holdout_rust.pass@1[C] >= holdout_rust.pass@1[I] + min_gain   (default +1.0pt)
  AND legacy_suite[C]  >= legacy_suite[I] - max_regression       (default 0.0pt)
  AND speed.tok_s[C]   >= speed.target * 0.95                     (deployment goal)
else: keep I, log reason, mark C rejected.
```

Rollback is trivial because the registry stores every published adapter/GGUF
and `current` is a pointer row. No weights are ever overwritten in place.

### 8. Speed track (why training alone won't hit 400–500 tok/s)

Speed at inference is a function of **model size, quantization, and runtime**,
not of training data. The harness therefore treats speed as a first-class
optimization axis:

- Candidate models are ranked by the `quality per tok/s` Pareto frontier.
- For the 400–500 tok/s target on 7900 XTX the realistic path is:
  **distill** verified Rust trajectories from the best 7–8B model into a
  1.5–3B student (SFT on the student with the strong model's verified
  outputs), then quantize (Q4_K_M/Q5) and benchmark. A 3B Q4 on 7900 XTX is
  in the right ballpark for 400+ tok/s; 7–8B is ~100–250.
- Speculative decoding (small draft model) is a config toggle evaluated by
  the speed benchmark.
- The gate's speed check prevents "smarter but unusable" checkpoints.

## Automation & supervision

- Implementation: single Rust binary (`cargo build --release`), SQLite state.
- Entry point: `selfed loop` — idempotent, resumes from SQLite state.
- Scheduling: systemd timer (daily) or cron; each run does as many
  generate/solve/verify iterations as fit its time budget, trains when due.
- Notifications: ntfy/webhook message at run end with counts (tasks, solves,
  pass rate, train triggered?, gate verdict). Human reviews the daily report;
  intervention is optional, never required.
- Failure containment: a crashed iteration logs and skips; two consecutive
  failed training runs pause the trainer until a human resets the flag.

## Honest limitations

- Verification strength bounds the loop: `reference_llm` tasks add noise;
  keep their weight low.
- Self-generated data can collapse diversity; the curator's dedup + balance
  + replay are the mitigation, not a cure. Monitor domain entropy in reports.
- LoRA-on-ROCm is workable but slower and less battle-tested than CUDA;
  expect ~2–4x slower QLoRA steps and pin ROCm/pytorch/torch-version combos
  in the runbook.