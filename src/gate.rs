//! Evaluation gate: adopt or reject a candidate checkpoint.
//!
//! Policy: adopt iff holdout pass@1 gain >= min_gain AND legacy suite did not
//! regress beyond max_regression AND decode tok/s >= 95% of target.

use anyhow::Result;
use serde_json::{json, Value};

use crate::config::Config;
use crate::engine::Engine;
use crate::eval::eval_suite;
use crate::store::Store;

pub fn run_gate(
    engine: &Engine,
    store: &Store,
    cfg: &Config,
    candidate_version: &str,
) -> Result<Value> {
    let incumbent = store.current_version()?;
    let inc_v = incumbent.map(|v| v.version);

    let cand_holdout = store
        .last_eval(candidate_version, "holdout_rust")?
        .unwrap_or_else(|| {
            eval_suite(engine, store, cfg, "holdout_rust", candidate_version).unwrap_or(json!({}))
        });
    let cand_legacy = store
        .last_eval(candidate_version, "legacy")?
        .unwrap_or_else(|| {
            eval_suite(engine, store, cfg, "legacy", candidate_version).unwrap_or(json!({}))
        });
    let cand_speed = engine.benchmark_decode(
        cfg.gate.speed.benchmark_prompt_tokens,
        cfg.gate.speed.benchmark_decode_tokens,
    )?;
    store.add_eval(candidate_version, "speed", &cand_speed)?;

    let mut report = json!({
        "candidate": candidate_version,
        "incumbent": inc_v,
        "holdout": cand_holdout,
        "legacy": cand_legacy,
        "speed": cand_speed,
    });

    let mut reasons: Vec<String> = Vec::new();
    let decode_tok_s = cand_speed["decode_tok_s"].as_f64().unwrap_or(0.0);
    let target = cfg.gate.speed.target_tok_s * 0.95;
    if decode_tok_s < target {
        reasons.push(format!(
            "speed {decode_tok_s:.0} tok/s < target {target:.0}"
        ));
    }

    if let Some(ref inc) = inc_v {
        let inc_holdout = store.last_eval(inc, "holdout_rust")?.unwrap_or(json!({}));
        let inc_legacy = store.last_eval(inc, "legacy")?.unwrap_or(json!({}));
        let gain = cand_holdout["pass@1"].as_f64().unwrap_or(0.0)
            - inc_holdout["pass@1"].as_f64().unwrap_or(0.0);
        let regress = cand_legacy["pass@any"].as_f64().unwrap_or(0.0)
            - inc_legacy["pass@any"].as_f64().unwrap_or(0.0);
        report["holdout_gain"] = json!(gain);
        report["legacy_delta"] = json!(regress);
        if gain < cfg.gate.min_gain_pass1 {
            reasons.push(format!(
                "holdout gain {gain:+.1} < {}",
                cfg.gate.min_gain_pass1
            ));
        }
        if regress < -cfg.gate.max_regression {
            reasons.push(format!("legacy regression {regress:+.1}"));
        }
    } else {
        report["note"] = json!("no incumbent; adopting candidate as first baseline");
    }

    if reasons.is_empty() {
        if let Some(ref inc) = inc_v {
            store.set_version_status(inc, "retired", None)?;
        }
        store.set_version_status(candidate_version, "current", Some(&report))?;
        report["verdict"] = json!("adopted");
        eprintln!("gate: ADOPT {candidate_version}");
    } else {
        store.set_version_status(candidate_version, "rejected", Some(&report))?;
        report["verdict"] = json!("rejected");
        report["reasons"] = json!(reasons);
        eprintln!("gate: REJECT {candidate_version}: {}", reasons.join("; "));
    }
    Ok(report)
}

pub fn format_report(report: &Value) -> String {
    serde_json::to_string_pretty(report).unwrap_or_else(|_| report.to_string())
}
