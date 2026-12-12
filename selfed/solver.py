"""Solver: current model attempts tasks N times; all samples are logged."""
from __future__ import annotations

import re
import sqlite3

from .engine import Engine

SYSTEM = (
    "You are a precise Rust programming assistant. For each task, respond with\n"
    "exactly two sections:\n"
    "<rationale>\n(a short plan, 2-6 sentences)\n</rationale>\n"
    "<code>\n```rust\n(your complete solution)\n```\n</code>\n"
    "For non-code tasks, put the final answer in <code> as plain text.\n"
)


def parse_response(text: str) -> tuple[str, str]:
    """Extract (rationale, code) from the structured contract; tolerant fallback."""
    rat = re.search(r"<rationale>\s*(.*?)\s*</rationale>", text, re.S)
    code = re.search(r"<code>\s*```?\w*\n?(.*?)\s*```?\s*</code>", text, re.S)
    if code:
        return (rat.group(1) if rat else ""), code.group(1).strip()
    return (rat.group(1) if rat else ""), text.strip()


def solve_task(engine: Engine, task: sqlite3.Row, samples: int,
               temperature: float, max_tokens: int) -> list[dict]:
    """Run `samples` attempts; return raw sample dicts (verification is separate)."""
    out = []
    for i in range(samples):
        res = engine.chat(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": task["prompt"]}],
            temperature=temperature, max_tokens=max_tokens)
        rationale, code = parse_response(res["text"])
        out.append({
            "task_id": task["task_id"],
            "sample_idx": i,
            "completion": res["text"],
            "rationale": rationale,
            "code": code,
            "prompt_tokens": res["prompt_tokens"],
            "latency_s": res["latency_s"],
            "tok_s": res["tok_s"],
        })
    return out