"""Data curator: filters verified trajectories, dedups, balances domains,
mixes replay from history, and emits a LLaMA-Factory ShareGPT dataset.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time

from .store import Store

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- MinHash --
def _shingles(text: str, k: int = 5) -> set[str]:
    toks = text.split()
    return {" ".join(toks[i:i + k]) for i in range(max(1, len(toks) - k + 1))}


def _minhash(sh: set[str], num: int = 64) -> list[int]:
    h = []
    for i in range(num):
        h.append(min(int(hashlib.blake2b(f"{s}|{i}".encode(), digest_size=8).hexdigest(), 16)
                     for s in sh) if sh else 0)
    return h


def _jaccard_mh(a: list[int], b: list[int]) -> float:
    return sum(x == y for x, y in zip(a, b)) / len(a)


# ---------------------------------------------------------------- curate ---
def curate(store: Store, cfg: dict) -> list[int]:
    """Mark trajectories `curated=1` that should enter the training pool.

    Rules (STaR-style):
      - passed=1 only (failures never train)
      - drop tasks solved by everyone (pass_rate >= max) or nearly nobody
        (< min): no learning signal / likely broken
      - dedup by MinHash over code+rationale (Jaccard >= threshold)
      - prefer per task: shortest passing solution with non-empty rationale
    """
    ccfg = cfg["curator"]
    threshold = float(ccfg.get("dedup_jaccard", 0.8))
    min_rate = float(ccfg.get("min_pass_rate", 0.15))
    max_rate = float(ccfg.get("max_pass_rate", 0.95))

    # candidate tasks: active train-split tasks with >=1 passing trajectory
    candidates = store.db.execute(
        "SELECT DISTINCT t.task_id, t.domain FROM tasks t "
        "JOIN trajectories tr ON tr.task_id = t.task_id "
        "WHERE t.status='active' AND tr.passed=1").fetchall()

    kept: list[tuple[str, dict]] = []  # (task_id, best_traj)
    for row in candidates:
        n, p = store.solve_stats(row["task_id"])
        rate = p / n if n else 0
        if rate < min_rate or rate > max_rate:
            continue
        trajs = [t for t in store.trajectories_for(row["task_id"]) if t["passed"]]
        # prefer shortest with rationale
        trajs.sort(key=lambda t: (not t["rationale"], t["prompt_tokens"] or 10**9))
        kept.append((row["task_id"], trajs[0]))

    # dedup
    seen: list[list[int]] = []
    chosen: list[tuple[str, dict]] = []
    for task_id, tr in kept:
        mh = _minhash(_shingles((tr["code"] or "") + " " + (tr["rationale"] or "")))
        if any(_jaccard_mh(mh, s) >= threshold for s in seen):
            continue
        seen.append(mh)
        chosen.append((task_id, tr))

    store.mark_curated([tr["id"] for _, tr in chosen])
    log.info("curated %d trajectories (from %d candidates)", len(chosen), len(kept))
    return [tr["id"] for _, tr in chosen]


# -------------------------------------------------------- dataset builder --
def build_dataset(store: Store, cfg: dict) -> tuple[str, int, list[str]]:
    """Produce a ShareGPT-format JSONL (new + replay mix). Returns (path, n, task_ids)."""
    ccfg = cfg["curator"]
    replay_ratio = float(ccfg.get("replay_ratio", 0.4))
    caps = ccfg.get("domain_caps", {})

    pool = store.curated_trajectories()
    by_domain: dict[str, list] = {}
    for t in pool:
        by_domain.setdefault(t["domain"] or "rust_code", []).append(t)

    total_target = len(pool)  # replay draws on top of new pool
    replay_n = int(total_target * replay_ratio / max(1e-9, 1 - replay_ratio))

    # replay = older curated trajectories (by created_at) not in current pool
    replay_pool = store.db.execute(
        "SELECT t.*, d.domain FROM trajectories t JOIN tasks d ON t.task_id=d.task_id "
        "WHERE t.curated=1 AND t.passed=1 ORDER BY t.created_at ASC LIMIT ?",
        (replay_n,)).fetchall()

    examples: list[dict] = []
    task_ids: list[str] = []

    def emit(tr):
        conversations = [
            {"from": "human", "value": _task_prompt(store, tr["task_id"])},
            {"from": "gpt", "value": tr["completion"]},
        ]
        examples.append({"conversations": conversations})
        task_ids.append(tr["task_id"])

    # new (global domain quotas from domain_caps percentages)
    import random
    random.seed(42)
    for domain, trajs in by_domain.items():
        share = float(caps.get(domain, 100)) / 100 if caps else 1.0
        quota = max(1, int(total_target * share)) if caps else len(trajs)
        for tr in random.sample(trajs, min(quota, len(trajs))):
            emit(tr)

    # replay (older examples; dedup against current task set)
    current = set(task_ids)
    for tr in replay_pool:
        if tr["task_id"] in current:
            continue
        emit(tr)

    version = store.next_version_id("ds_")
    out_dir = cfg["paths"]["workdir"]
    import os
    os.makedirs(out_dir, exist_ok=True)
    path = f"{out_dir}/{version}.jsonl"
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    store.add_dataset(version, path, len(examples), replay_ratio,
                      sorted(set(task_ids)))
    log.info("dataset %s: %d examples (%d new + %d replay) -> %s",
             version, len(examples), len(by_domain), len(examples) - len(current), path)
    return version, len(examples), sorted(set(task_ids))


def _task_prompt(store: Store, task_id: str) -> str:
    r = store.db.execute("SELECT prompt FROM tasks WHERE task_id=?",
                         (task_id,)).fetchone()
    return r["prompt"] if r else ""