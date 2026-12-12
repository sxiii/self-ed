"""Evaluation gate: adopt or reject a candidate checkpoint.

Policy (see docs/ARCHITECTURE.md):
  adopt iff holdout pass@1 gain >= min_gain
        AND legacy suite did not regress beyond max_regression
        AND decode tok/s >= 95% of the deployment speed target.
"""
from __future__ import annotations

import json
import logging

from .engine import Engine
from .eval_harness import eval_suite
from .store import Store

log = logging.getLogger(__name__)


def run_gate(engine: Engine, store: Store, cfg: dict,
             candidate_version: str) -> dict:
    gcfg = cfg["gate"]
    min_gain = float(gcfg.get("min_gain_pass1", 1.0))
    max_regression = float(gcfg.get("max_regression", 0.0))
    target_tok_s = float(gcfg.get("speed", {}).get("target_tok_s", 100))

    incumbent = store.current_version()
    inc_v = incumbent["version"] if incumbent else None

    cand_holdout = store.last_eval(candidate_version, "holdout_rust") \
        or eval_suite(engine, store, cfg, "holdout_rust", candidate_version)
    cand_legacy = store.last_eval(candidate_version, "legacy") \
        or eval_suite(engine, store, cfg, "legacy", candidate_version)
    cand_speed = engine.benchmark_decode(
        int(gcfg.get("speed", {}).get("benchmark_prompt_tokens", 512)),
        int(gcfg.get("speed", {}).get("benchmark_decode_tokens", 256)))
    store.add_eval(candidate_version, "speed", {"suite": "speed", **cand_speed})

    report: dict = {
        "candidate": candidate_version,
        "incumbent": inc_v,
        "holdout": cand_holdout,
        "legacy": cand_legacy,
        "speed": cand_speed,
    }

    reasons = []
    if cand_speed["decode_tok_s"] < target_tok_s * 0.95:
        reasons.append(f"speed {cand_speed['decode_tok_s']:.0f} tok/s "
                       f"< target {target_tok_s * 0.95:.0f}")

    if inc_v:
        inc_holdout = store.last_eval(inc_v, "holdout_rust") or {}
        inc_legacy = store.last_eval(inc_v, "legacy") or {}
        gain = cand_holdout.get("pass@1", 0) - inc_holdout.get("pass@1", 0)
        regress = cand_legacy.get("pass@any", 0) - inc_legacy.get("pass@any", 0)
        report["holdout_gain"] = gain
        report["legacy_delta"] = regress
        if gain < min_gain:
            reasons.append(f"holdout gain {gain:+.1f} < {min_gain}")
        if regress < -max_regression:
            reasons.append(f"legacy regression {regress:+.1f}")
    else:
        report["note"] = "no incumbent; adopting candidate as first baseline"

    if reasons:
        report["verdict"] = "rejected"
        report["reasons"] = reasons
        store.set_version_status(candidate_version, "rejected", report)
        log.warning("gate REJECT %s: %s", candidate_version, "; ".join(reasons))
    else:
        # promote: demote incumbent, mark candidate current
        if inc_v:
            store.set_version_status(inc_v, "retired")
        store.set_version_status(candidate_version, "current", report)
        report["verdict"] = "adopted"
        log.info("gate ADOPT %s", candidate_version)
    return report


def format_report(report: dict) -> str:
    return json.dumps(report, indent=2, ensure_ascii=False)