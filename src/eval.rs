//! Evaluation harness: runs a model over frozen suites.
//! Suites: holdout_rust | legacy | speed.

use anyhow::Result;
use serde_json::{json, Value};

use crate::config::Config;
use crate::engine::Engine;
use crate::solver::solve_task;
use crate::store::Store;
use crate::types::Task;
use crate::verifier::verify;

pub fn eval_suite(
    engine: &Engine,
    store: &Store,
    cfg: &Config,
    suite: &str,
    model_version: &str,
) -> Result<Value> {
    if suite == "speed" {
        return speed_bench(engine, cfg);
    }

    let tasks: Vec<Task> = if suite == "holdout_rust" {
        store.tasks(Some("holdout"), None, None)?
    } else {
        // legacy: active tasks, capped by gate.legacy_max_tasks (0 = all)
        let cap = if cfg.gate.legacy_max_tasks > 0 {
            Some(cfg.gate.legacy_max_tasks)
        } else {
            None
        };
        store.tasks(None, None, cap)?
    };

    let workdir = &cfg.paths.workdir;
    let mut n_tasks = 0;
    let mut passed_any = 0;
    let mut passed_first = 0;

    for task in &tasks {
        n_tasks += 1;
        let samples = solve_task(engine, task, &cfg.solver)?;
        let mut results = Vec::new();
        for s in samples {
            let res = verify(task, &s, cfg, workdir);
            store.add_trajectory(
                &task.task_id,
                model_version,
                s.sample_idx,
                Some(s.prompt_tokens),
                &s.completion,
                Some(&s.rationale),
                Some(&s.code),
                s.latency_s,
                s.tok_s,
                res.passed,
                &res.detail,
            )?;
            results.push(res.passed);
        }
        if results.iter().any(|p| *p) {
            passed_any += 1;
        }
        if results.first() == Some(&true) {
            passed_first += 1;
        }
    }

    let metrics = json!({
        "suite": suite,
        "n_tasks": n_tasks,
        "pass@1": if n_tasks > 0 { 100.0 * passed_first as f64 / n_tasks as f64 } else { 0.0 },
        "pass@any": if n_tasks > 0 { 100.0 * passed_any as f64 / n_tasks as f64 } else { 0.0 },
        "model_version": model_version,
    });
    store.add_eval(model_version, suite, &metrics)?;
    eprintln!("eval {model_version} on {suite}: {metrics}");
    Ok(metrics)
}

pub fn speed_bench(engine: &Engine, cfg: &Config) -> Result<Value> {
    let bench = engine.benchmark_decode(
        cfg.gate.speed.benchmark_prompt_tokens,
        cfg.gate.speed.benchmark_decode_tokens,
    )?;
    let mut out = bench;
    if let Some(map) = out.as_object_mut() {
        map.insert("suite".into(), json!("speed"));
    }
    Ok(out)
}
