# Free Data & API Sources

Everything below is free to use within stated terms. License column matters:
it constrains what we may bake into training data and any future releases.

## Task sources (with automatic verification)

| Source | What you get | Verification | License | Use |
|---|---|---|---|---|
| **Exercism Rust track** | ~100 exercises: prompt + canonical tests + community solutions | `cargo test` (strong) | MIT (exercises), varies per solution — use prompts+tests only | Seeds + **holdout eval** |
| **Exercism other tracks** (go/python) ported prompts | extra Rust-adjacent practice | adapted tests | MIT | generalization |
| **HumanEval / MBPP** | short function-level problems | unit tests (built-in) | MIT / Apache-2.0 | bootstrap SFT |
| **APPS / CodeContests subsets** | competitive-style problems | testcases (check per-split licenses) | CC-BY-4.0 (APPS); CodeContests: research-only | bootstrap, low weight |
| **CRUXEval** | input/output prediction on small programs | exact I/O match (strong) | MIT-ish (permissive) | cheap, many tasks |
| **rust-lang docs** (`doc.rust-lang.org/std`, nightly docs) | API facts for doc-QA tasks | fact-containment check | CC-BY / MIT dual | `rust_docs` domain |
| **The Stack v2 / StarCoder data** (Rust subset) | raw Rust repos | none directly — used as *pretraining-style* SFT only after permissive-license filtering | per-file licenses | large background SFT, filtered to permissive |

Rule: **seeds/holdout come only from MIT-licensed sources** (Exercism,
HumanEval) so the eval set can never leak into training data by license or
provenance ambiguity.

## Free LLM APIs (task generation, mutation, weak judging)

| Provider | Free tier | Used for |
|---|---|---|
| **Google AI Studio (Gemini)** | generous daily request quota on free models | task generation, task mutation (harder variants), rubric judging |
| **Groq** | free tier with fast inference | high-volume task generation |
| **OpenRouter `:free` models** | rotating free models | fallback generation, `reference_llm` judging |
| **Local llama-server (7900 XTX)** | free, unlimited | STaR self-generation — the *primary* long-term source |

All API keys go in `.env` (gitignored). The generator rate-limits per
provider and degrades gracefully to self-generation when quotas are spent.

## Bootstrap plan (matches the MVP ordering)

1. Seed ~200–500 verified tasks: Exercism Rust (prompts+tests), HumanEval,
   CRUXEval, doc-QA from std docs. No model-generated data yet.
2. Eval harness measures the base model on the frozen holdout.
3. Log everything; first QLoRA run on *hand-vetted* verified successes only.
4. Compare vs old checkpoint on the same holdout (the gate).
5. Only then enable API task generation and self-generation.