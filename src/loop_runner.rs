//! Orchestrator: the autonomous loop.
//! One invocation: generate -> solve/verify iterations -> [train -> gate].

use std::time::Instant;

use anyhow::Result;

use crate::config::Config;
use crate::engine::Engine;
use crate::gate::run_gate;
use crate::generator::generate_tasks;
use crate::notify::notify;
use crate::solver::solve_task;
use crate::store::Store;
use crate::trainer::train;
use crate::verifier::verify;

pub struct Loop {
    cfg: Config,
    store: Store,
    engine: Engine,
}

#[derive(Default)]
pub struct Summary {
    pub iterations: u32,
    pub generated: u32,
    pub trained: bool,
    pub gate: Option<String>,
}

impl Loop {
    pub fn new(cfg: Config) -> Result<Self> {
        std::fs::create_dir_all(&cfg.paths.workdir)?;
        let store = Store::open(&cfg.paths.db)?;
        let engine = Engine::new(&cfg.engine);
        Ok(Self { cfg, store, engine })
    }

    fn iteration(&self, i: u32) -> Result<bool> {
        let tasks = self.store.tasks(Some("train"), None, Some(1))?;
        let Some(task) = tasks.first() else {
            return Ok(false);
        };
        let current = self.store.current_version()?;
        let model_v = current.map(|c| c.version).unwrap_or_else(|| "base".into());

        let samples = solve_task(&self.engine, task, &self.cfg.solver)?;
        for s in samples {
            let res = verify(task, &s, &self.cfg, &self.cfg.paths.workdir);
            self.store.add_trajectory(
                &task.task_id,
                &model_v,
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
        }
        let (n, p) = self.store.solve_stats(&task.task_id)?;
        eprintln!("iter {i}: {} -> {p}/{n} passed", task.task_id);
        Ok(true)
    }

    pub fn run(&mut self, time_budget_s: Option<u64>) -> Result<Summary> {
        let budget = time_budget_s.unwrap_or(self.cfg.loop_cfg.time_budget_s);
        let max_iters = self.cfg.loop_cfg.iterations_per_run;
        let t0 = Instant::now();

        if !self.engine.healthy() {
            anyhow::bail!(
                "llama-server not reachable at {}. Start it first (see docs/RUNBOOK.md).",
                self.cfg.engine.url
            );
        }

        let mut summary = Summary::default();

        // 1. Task generation (once per run).
        match generate_tasks(&self.store, &self.cfg) {
            Ok(n) => summary.generated = n,
            Err(e) => eprintln!("task generation failed (continuing): {e:#}"),
        }

        // 2. Solve/verify iterations.
        let train_every = self.cfg.training.train_every_iters;
        let start_iter = self.store.get_state_i64("iter_count")? as u32;
        let mut failures = self.store.get_state_i64("train_failures")? as u32;
        let max_failures = self.cfg.training.max_consecutive_failures;
        let mut train_paused = failures >= max_failures;

        for i in 1..=max_iters {
            if t0.elapsed().as_secs() > budget {
                break;
            }
            let idx = start_iter + i;
            if !self.iteration(idx)? {
                break;
            }
            summary.iterations += 1;
            self.store.set_state("iter_count", &idx.to_string())?;

            // 3. Training trigger.
            if self.cfg.training.enabled && idx.is_multiple_of(train_every) && !train_paused {
                eprintln!("training trigger at iter {idx}");
                match train(&self.store, &self.cfg, None, false) {
                    Ok(_) => {
                        summary.trained = true;
                        self.store.set_state("train_failures", "0")?;
                        failures = 0;
                        // 4. Gate the new candidate.
                        if let Ok(Some(candidate)) = self.store.latest_candidate() {
                            match run_gate(&self.engine, &self.store, &self.cfg, &candidate) {
                                Ok(report) => {
                                    summary.gate =
                                        Some(report["verdict"].as_str().unwrap_or("?").to_string());
                                    notify(
                                        &self.cfg,
                                        &format!(
                                            "self-ed gate: {}",
                                            summary.gate.as_deref().unwrap_or("?")
                                        ),
                                        &gate_text(&report),
                                    );
                                }
                                Err(e) => eprintln!("gate failed: {e:#}"),
                            }
                        }
                    }
                    Err(e) => {
                        failures += 1;
                        self.store
                            .set_state("train_failures", &failures.to_string())?;
                        eprintln!("training failed ({failures}/{max_failures}): {e:#}");
                        notify(&self.cfg, "self-ed: training FAILED", &e.to_string());
                        if failures >= max_failures {
                            train_paused = true;
                            notify(
                                &self.cfg,
                                "self-ed: trainer PAUSED",
                                "Too many consecutive failures; human reset needed.",
                            );
                        }
                    }
                }
            }
        }

        notify(&self.cfg, "self-ed run finished", &summary_text(&summary));
        eprintln!(
            "run summary: iterations={} generated={} trained={} gate={:?}",
            summary.iterations, summary.generated, summary.trained, summary.gate
        );
        Ok(summary)
    }
}

fn gate_text(report: &serde_json::Value) -> String {
    format!(
        "candidate={} verdict={}\nholdout={}% legacy={}%\nspeed={:.0} tok/s\n{}",
        report["candidate"].as_str().unwrap_or("?"),
        report["verdict"].as_str().unwrap_or("?"),
        report["holdout"]["pass@1"].as_f64().unwrap_or(0.0),
        report["legacy"]["pass@any"].as_f64().unwrap_or(0.0),
        report["speed"]["decode_tok_s"].as_f64().unwrap_or(0.0),
        report["reasons"]
            .as_array()
            .map(|r| r
                .iter()
                .filter_map(|v| v.as_str())
                .collect::<Vec<_>>()
                .join("; "))
            .unwrap_or_else(|| "adopted".into()),
    )
}

fn summary_text(s: &Summary) -> String {
    format!(
        "iterations={} new_tasks={} trained={} gate={:?}",
        s.iterations, s.generated, s.trained, s.gate
    )
}
