#!/usr/bin/env python3
"""Convert saurabh5/rlvr-code-data-Rust parquet shards to self-ed TaskIn JSONL.

Filters, dedups (within batch and against the existing task store), and wraps
bare assert test cases into cargo_test files calling `solution::` API.

Usage: python3 scripts/import_external_rust.py --limit 250 > runs/external_import.jsonl
"""

import argparse
import hashlib
import json
import random
import re
import sqlite3
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SOURCE_URL = "https://huggingface.co/datasets/saurabh5/rlvr-code-data-Rust"

PUB_RE = re.compile(r"^(fn|struct|enum|trait|type|const|static|mod)\b", re.M)


def make_public(code: str) -> str:
    return PUB_RE.sub(r"pub \1", code)


def as_list(v):
    if isinstance(v, list):
        return [str(x) for x in v]
    if isinstance(v, str):
        s = v.strip()
        if s.startswith("["):
            try:
                import ast

                return [str(x) for x in ast.literal_eval(s)]
            except Exception:
                pass
        return [s] if s else []
    return []


def build_tests(cases: list[str]) -> str:
    """Wrap each assert-case into its own #[test] fn importing solution::*."""
    parts = ["use solution::*;\n"]
    for i, case in enumerate(cases):
        case = case.strip().rstrip(";")
        if not case.startswith("assert"):
            continue
        parts.append(f"#[test]\nfn case_{i}() {{\n    {case};\n}}\n")
    return "\n".join(parts) if len(parts) > 1 else ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=250)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard-glob", default=str(REPO / "data/external/*.parquet"))
    ap.add_argument("--db", default=str(REPO / "runs/selfed.sqlite"))
    args = ap.parse_args()

    import pyarrow.parquet as pq

    # Existing prompts for dedup.
    existing = set()
    try:
        con = sqlite3.connect(args.db)
        for (p,) in con.execute("SELECT prompt FROM tasks"):
            existing.add(re.sub(r"\s+", " ", p)[:200].strip().lower())
    except Exception:
        pass

    rows = []
    seen = set()
    import glob as globmod

    for shard in sorted(globmod.glob(args.shard_glob)):
        table = pq.read_table(shard, columns=["translated_problem", "translated_solution",
                                              "translated_test_cases"])
        for batch in table.to_batches():
            d = batch.to_pylist()
            for r in d:
                prompt = (r.get("translated_problem") or "").strip()
                solution = (r.get("translated_solution") or "").strip()
                cases = as_list(r.get("translated_test_cases"))
                if not (80 <= len(prompt) <= 3000):
                    continue
                if not solution or "fn main(" in solution:
                    continue
                if not cases:
                    continue
                key = hashlib.sha256(re.sub(r"\s+", " ", prompt)[:300].encode()).hexdigest()
                norm = re.sub(r"\s+", " ", prompt)[:200].strip().lower()
                if key in seen or norm in existing:
                    continue
                seen.add(key)
                rows.append((prompt, solution, cases))

    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.limit]

    imported = 0
    for prompt, solution, cases in rows:
        tests = build_tests(cases)
        if not tests:
            continue
        task = {
            "task_id": None,
            "domain": "rust_code",
            "difficulty": 2,
            "provenance": "external",
            "eval_split": None,
            "prompt": prompt,
            "verifier": {
                "kind": "cargo_test",
                "tests": [tests],
                "reference": make_public(solution),
                "timeout_s": 60,
            },
            "source_url": SOURCE_URL,
        }
        print(json.dumps(task, ensure_ascii=False))
        imported += 1
    print(f"# emitted {imported} tasks", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())