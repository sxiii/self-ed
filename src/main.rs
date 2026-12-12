//! CLI entry point: selfed <command>.

use anyhow::Result;
use clap::{Parser, Subcommand};

mod config;
mod curator;
mod engine;
mod eval;
mod gate;
mod generator;
mod loop_runner;
mod mock_server;
mod notify;
mod seed;
mod solver;
mod store;
mod trainer;
mod types;
mod verifier;

#[derive(Parser)]
#[command(
    name = "selfed",
    about = "Self-improving training harness for small models"
)]
struct Cli {
    /// Config YAML override (merged over configs/default.yaml)
    #[arg(short, long)]
    config: Option<String>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Import built-in seed/holdout tasks
    Seed {
        /// Also import Exercism Rust practice exercises (verifier-first)
        #[arg(long)]
        exercism: bool,
    },
    /// Import tasks from a JSONL file (one TaskIn per line; verifier-first)
    Import {
        /// Path to JSONL file
        path: String,
    },
    /// Run the autonomous loop (generate -> solve -> verify -> [train -> gate])
    Loop {
        /// Wall-clock budget for this run (seconds)
        #[arg(long)]
        time_budget: Option<u64>,
    },
    /// Evaluate a model version on a suite
    Eval {
        /// holdout_rust | legacy | speed
        #[arg(long, default_value = "holdout_rust")]
        suite: String,
        /// Model version (default: current)
        #[arg(long)]
        model: Option<String>,
    },
    /// Curate trajectories into the training pool
    Curate,
    /// Curate + build the training dataset (without launching training)
    Dataset,
    /// Build a DPO/ORPO preference dataset (chosen=passed, rejected=failed)
    PrefDataset,
    /// Generate N fresh holdout tasks from the teacher (clean eval set,
    /// never admitted to training)
    GenHoldout {
        #[arg(long, default_value = "20")]
        n: u32,
    },
    /// Build dataset + run one QLoRA job
    Train {
        /// Train on preference pairs (DPO/ORPO) instead of SFT
        #[arg(long)]
        pref: bool,
    },
    /// Run the evaluation gate on a candidate
    Gate {
        #[arg(long)]
        candidate: String,
    },
    /// Register an externally-trained checkpoint (no training run)
    Register {
        version: String,
        #[arg(long, default_value = "lora")]
        kind: String,
        #[arg(long)]
        path: String,
        #[arg(long)]
        parent: Option<String>,
    },
    /// Re-point `current` to a registered version (rollback/forward)
    Promote { version: String },
    /// Run a mock inference server (dry-runs without a GPU)
    MockServer {
        #[arg(long, default_value = "18095")]
        port: u16,
        /// Probability that a known task gets its reference solution
        #[arg(long, default_value = "0.6")]
        pass_rate: f64,
    },
    /// Print state summary
    Report,
    /// Show engine + DB status
    Status,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let cfg = config::load(cli.config.as_deref())?;

    match cli.cmd {
        Cmd::Seed { exercism } => {
            let store = store::Store::open(&cfg.paths.db)?;
            let n = seed::seed_all(&store)?;
            let mut total = n;
            if exercism {
                total += seed::seed_exercism(&store, &cfg)?;
            }
            println!("seeded {total} tasks");
        }
        Cmd::Import { path } => {
            let store = store::Store::open(&cfg.paths.db)?;
            let text = std::fs::read_to_string(&path)?;
            let mut imported = 0u32;
            let mut rejected = 0u32;
            for (i, line) in text.lines().enumerate() {
                let line = line.trim();
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                let task: types::TaskIn = match serde_json::from_str(line) {
                    Ok(t) => t,
                    Err(e) => {
                        eprintln!("import: line {} skipped: {e}", i + 1);
                        rejected += 1;
                        continue;
                    }
                };
                // Verifier-first: admit only if the reference solution passes.
                let res = verifier::verify_admission(&task, &cfg, &cfg.paths.workdir);
                if res.passed {
                    store.add_task(&task)?;
                    imported += 1;
                } else {
                    rejected += 1;
                }
                if (imported + rejected) % 10 == 0 {
                    eprintln!("import: {imported} admitted, {rejected} rejected");
                }
            }
            println!("import: {imported} admitted, {rejected} rejected");
        }
        Cmd::Loop { time_budget } => {
            let mut l = loop_runner::Loop::new(cfg)?;
            l.run(time_budget)?;
        }
        Cmd::Eval { suite, model } => {
            let store = store::Store::open(&cfg.paths.db)?;
            let current = store.current_version()?;
            let model = model
                .unwrap_or_else(|| current.map(|c| c.version).unwrap_or_else(|| "base".into()));
            let engine = engine::Engine::new(&cfg.engine);
            let metrics = eval::eval_suite(&engine, &store, &cfg, &suite, &model)?;
            println!("{}", serde_json::to_string_pretty(&metrics)?);
        }
        Cmd::Curate => {
            let store = store::Store::open(&cfg.paths.db)?;
            let ids = curator::curate(&store, &cfg)?;
            println!("curated {} trajectories", ids.len());
        }
        Cmd::Dataset => {
            let store = store::Store::open(&cfg.paths.db)?;
            curator::curate(&store, &cfg)?;
            let (version, path, n) = curator::build_dataset(&store, &cfg)?;
            println!("dataset {version}: {n} examples -> {path}");
        }
        Cmd::Train { pref } => {
            let store = store::Store::open(&cfg.paths.db)?;
            let meta = trainer::train(&store, &cfg, None, pref)?;
            println!("{}", serde_json::to_string_pretty(&meta)?);
        }
        Cmd::PrefDataset => {
            let store = store::Store::open(&cfg.paths.db)?;
            let (version, path, n) = curator::build_preference_dataset(&store, &cfg)?;
            println!("preference dataset {version}: {n} pairs -> {path}");
        }
        Cmd::GenHoldout { n } => {
            let store = store::Store::open(&cfg.paths.db)?;
            let admitted = generator::generate_holdout(&store, &cfg, n)?;
            println!("gen-holdout: {admitted} fresh holdout tasks admitted");
        }
        Cmd::Gate { candidate } => {
            let store = store::Store::open(&cfg.paths.db)?;
            let engine = engine::Engine::new(&cfg.engine);
            let report = gate::run_gate(&engine, &store, &cfg, &candidate)?;
            println!("{}", gate::format_report(&report));
        }
        Cmd::Register {
            version,
            kind,
            path,
            parent,
        } => {
            let store = store::Store::open(&cfg.paths.db)?;
            store.add_model_version(
                &version,
                &kind,
                &path,
                parent.as_deref(),
                None,
                &serde_json::json!({"registered": true}),
            )?;
            println!("registered {version} ({kind}) at {path}");
        }
        Cmd::Promote { version } => {
            let store = store::Store::open(&cfg.paths.db)?;
            store.set_version_status(&version, "current", None)?;
            println!("promoted {version}");
        }
        Cmd::MockServer { port, pass_rate } => {
            let store = store::Store::open(&cfg.paths.db)?;
            let server = mock_server::MockServer::from_store(&store, port, pass_rate)?;
            server.run()?;
        }
        Cmd::Report => {
            let store = store::Store::open(&cfg.paths.db)?;
            println!(
                "tasks: {} active ({} llm_api, {} seed)",
                store.task_count(None)?,
                store.task_count(Some("llm_api"))?,
                store.task_count(Some("seed"))?
            );
            let current = store.current_version()?;
            println!(
                "current model: {}",
                current
                    .map(|c| c.version)
                    .unwrap_or_else(|| "(none)".into())
            );
            let iter_count = store.get_state("iter_count")?.unwrap_or_else(|| "0".into());
            let train_failures = store
                .get_state("train_failures")?
                .unwrap_or_else(|| "0".into());
            println!("iteration count: {iter_count}");
            println!("train failures: {train_failures}");
        }
        Cmd::Status => {
            let engine = engine::Engine::new(&cfg.engine);
            println!(
                "student {}: {}",
                cfg.engine.url,
                if engine.healthy() {
                    "OK"
                } else {
                    "UNREACHABLE"
                }
            );
            match engine::teacher(&cfg) {
                Some(t) => println!(
                    "teacher {}: {}",
                    cfg.teacher.url,
                    if t.healthy() { "OK" } else { "UNREACHABLE" }
                ),
                None => println!("teacher: disabled"),
            }
        }
    }
    Ok(())
}
