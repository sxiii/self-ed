"""Orchestrator: the autonomous loop.

One invocation of `selfed loop`:
  1. generate new tasks (free-tier APIs; verifier-first admission)
  2. run solve+verify iterations on train-split tasks
  3. every `train_every_iters` iterations: curate -> build dataset -> QLoRA train
  4. gate the candidate; adopt or reject; notify

Idempotent and resumable: state lives in SQLite (`loop_state`).
"""
from __future__ import annotations

import logging
import time

from . import generator, notify
from .engine import Engine, EngineError
from .eval_harness import eval_suite
from .gate import run_gate
from .solver import solve_task
from .store import Store
from . import verifier
from .trainer import train

log = logging.getLogger(__name__)


class Loop:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.store = Store(cfg["paths"]["db"])
        self.engine = Engine(cfg["engine"]["url"], cfg["engine"].get("api_key", ""),
                             int(cfg["engine"].get("context", 8192)))
        import os
        os.makedirs(cfg["paths"]["workdir"], exist_ok=True)

    # ------------------------------------------------------------------ iter
    def _iteration(self, i: int) -> bool:
        """One solve+verify iteration on a random train task. False = nothing to do."""
        task = self.store.tasks(split="train", limit=1)
        if not task:
            return False
        task = task[0]
        current = self.store.current_version()
        model_v = current["version"] if current else "base"
        scfg = self.cfg["solver"]
        samples = solve_task(self.engine, task, int(scfg["samples_per_task"]),
                             float(scfg["temperature"]),
                             int(scfg["max_tokens"]))
        for s in samples:
            s["task_id"] = task["task_id"]
            s["model_version"] = model_v
            res = verifier.verify(task, s, self.cfg, self.cfg["paths"]["workdir"])
            s["passed"] = res.passed
            s["verifier_detail"] = res.detail
            self.store.add_trajectory(s)
        n, p = self.store.solve_stats(task["task_id"])
        log.info("iter %d: %s -> %d/%d passed", i, task["task_id"], p, n)
        return True

    # ------------------------------------------------------------------ run
    def run(self, time_budget_s: int | None = None) -> dict:
        cfg = self.cfg
        lcfg = cfg["loop"]
        max_iters = int(lcfg.get("iterations_per_run", 50))
        budget = time_budget_s or int(lcfg.get("time_budget_s", 21600))
        t0 = time.time()

        if not self.engine.healthy():
            raise EngineError(
                f"llama-server not reachable at {cfg['engine']['url']}. "
                "Start it first (see docs/RUNBOOK.md).")

        summary = {"iterations": 0, "generated": 0, "trained": None, "gate": None}

        # 1. task generation (once per run)
        try:
            summary["generated"] = generator.generate_tasks(self.store, cfg)
        except Exception as e:
            log.warning("task generation failed (continuing): %s", e)

        # 2. solve/verify iterations
        train_every = int(cfg["training"].get("train_every_iters", 20))
        start_iter = int(self.store.get_state("iter_count", "0"))
        failures = int(self.store.get_state("train_failures", "0"))
        train_paused = failures >= int(cfg["training"].get("max_consecutive_failures", 2))

        for i in range(1, max_iters + 1):
            if time.time() - t0 > budget:
                break
            idx = start_iter + i
            done = self._iteration(idx)
            if not done:
                break
            summary["iterations"] += 1
            self.store.set_state("iter_count", str(idx))

            # 3. training trigger
            if (cfg["training"].get("enabled", True) and done
                    and idx % train_every == 0 and not train_paused):
                log.info("training trigger at iter %d", idx)
                try:
                    meta = train(self.store, cfg)
                    summary["trained"] = meta
                    self.store.set_state("train_failures", "0")
                    failures = 0
                    # 4. gate the new candidate
                    cur = self.store.db.execute(
                        "SELECT version FROM model_versions WHERE status='candidate'"
                        " ORDER BY created_at DESC LIMIT 1").fetchone()
                    if cur:
                        report = run_gate(self.engine, self.store, cfg, cur["version"])
                        summary["gate"] = report["verdict"]
                        notify.notify(cfg, f"self-ed gate: {report['verdict']}",
                                      self._gate_text(report))
                except Exception as e:
                    failures += 1
                    self.store.set_state("train_failures", str(failures))
                    log.error("training failed (%d/%s): %s", failures,
                              cfg["training"].get("max_consecutive_failures", 2), e)
                    notify.notify(cfg, "self-ed: training FAILED", str(e))
                    if failures >= int(cfg["training"].get("max_consecutive_failures", 2)):
                        train_paused = True
                        notify.notify(cfg, "self-ed: trainer PAUSED",
                                      "Too many consecutive failures; human reset needed.")

        # final report
        notify.notify(cfg, "self-ed run finished", self._summary_text(summary))
        log.info("run summary: %s", summary)
        return summary

    # ------------------------------------------------------------- helpers
    def _gate_text(self, report: dict) -> str:
        return (f"candidate={report['candidate']} verdict={report['verdict']}\n"
                f"holdout={report['holdout'].get('pass@1')}% "
                f"legacy={report['legacy'].get('pass@any')}%\n"
                f"speed={report['speed'].get('decode_tok_s', 0):.0f} tok/s\n"
                + ("; ".join(report.get("reasons", [])) or "adopted"))

    def _summary_text(self, s: dict) -> str:
        return (f"iterations={s['iterations']} new_tasks={s['generated']} "
                f"trained={bool(s['trained'])} gate={s['gate']}")