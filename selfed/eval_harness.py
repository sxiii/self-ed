"""Evaluation harness: runs a model over frozen suites and records metrics.

Suites:
  holdout_rust — held-out tasks (eval_split='holdout'), pass@1 and pass@n
  legacy       — regression suite (replay-era tasks; same mechanics)
  speed        — decode/prompt tok/s benchmark on the target GPU
"""
from __future__ import annotations

import logging

from . import verifier
from .engine import Engine
from .solver import solve_task
from .store import Store

log = logging.getLogger(__name__)


def eval_suite(engine: Engine, store: Store, cfg: dict, suite: str,
               model_version: str) -> dict:
    if suite == "speed":
        return _speed(engine, cfg)
    split = "holdout" if suite == "holdout_rust" else "train"
    tasks = store.tasks(split=split if suite == "holdout_rust" else None)
    if suite == "legacy":
        # legacy = tasks curated before the candidate's parent version existed
        tasks = store.db.execute(
            "SELECT * FROM tasks WHERE status='active' AND eval_split IS NOT NULL "
            "ORDER BY created_at ASC").fetchall()
    scfg = cfg["solver"]
    n_samples = max(1, int(scfg.get("samples_per_task", 4)))
    workdir = cfg["paths"]["workdir"]

    n_tasks = passed_any = passed_first = 0
    for task in tasks:
        n_tasks += 1
        samples = solve_task(engine, task, n_samples,
                             float(scfg.get("temperature", 0.7)),
                             int(scfg.get("max_tokens", 2048)))
        results = []
        for i, s in enumerate(samples):
            s["task_id"] = task["task_id"]
            s["model_version"] = model_version
            res = verifier.verify(task, s, cfg, workdir)
            s["passed"] = res.passed
            s["verifier_detail"] = res.detail
            store.add_trajectory(s)
            results.append(res.passed)
        passed_any += any(results)
        passed_first += bool(results and results[0])

    metrics = {
        "suite": suite,
        "n_tasks": n_tasks,
        "pass@1": round(100 * passed_first / n_tasks, 2) if n_tasks else 0.0,
        "pass@any": round(100 * passed_any / n_tasks, 2) if n_tasks else 0.0,
        "model_version": model_version,
    }
    store.add_eval(model_version, suite, metrics)
    log.info("eval %s on %s: %s", model_version, suite, metrics)
    return metrics


def _speed(engine: Engine, cfg: dict) -> dict:
    scfg = cfg["gate"].get("speed", {})
    bench = engine.benchmark_decode(
        int(scfg.get("benchmark_prompt_tokens", 512)),
        int(scfg.get("benchmark_decode_tokens", 256)))
    metrics = {"suite": "speed", **bench}
    return metrics