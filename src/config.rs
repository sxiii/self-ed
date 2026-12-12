//! Config loading: configs/default.yaml + optional override file, deep-merged.

use std::path::Path;

use anyhow::{Context, Result};
use serde::Deserialize;
use serde_yaml::Value;

#[derive(Debug, Deserialize, Default, Clone)]
#[serde(default)]
pub struct Config {
    pub paths: Paths,
    pub engine: EngineCfg,
    pub teacher: TeacherCfg,
    pub solver: SolverCfg,
    pub generator: GeneratorCfg,
    pub verification: VerificationCfg,
    pub curator: CuratorCfg,
    pub training: TrainingCfg,
    pub gate: GateCfg,
    #[serde(rename = "loop")]
    pub loop_cfg: LoopCfg,
    pub notify: NotifyCfg,
}

#[derive(Debug, Deserialize, Default, Clone)]
#[serde(default)]
pub struct Paths {
    pub db: String,
    pub workdir: String,
    pub models: String,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct EngineCfg {
    pub url: String,
    pub api_key: String,
    pub context: u32,
}

impl Default for EngineCfg {
    fn default() -> Self {
        Self {
            url: "http://127.0.0.1:18095".into(),
            api_key: String::new(),
            context: 32768,
        }
    }
}

/// Teacher engine: a big local model (e.g. MAD-Engine serving Qwen4-35B-A3B)
/// used for task generation/curation. The student (`engine`) is solved/evaled
/// separately and may live on another machine. Disabled by default; when
/// `enabled` is false or `url` empty, the generator falls back to external
/// API providers.
#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct TeacherCfg {
    pub enabled: bool,
    pub url: String,
    pub api_key: String,
    pub daily_limit: u32,
}

impl Default for TeacherCfg {
    fn default() -> Self {
        Self {
            enabled: false,
            url: String::new(),
            api_key: String::new(),
            daily_limit: 2000,
        }
    }
}

#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct SolverCfg {
    pub samples_per_task: u32,
    pub temperature: f64,
    pub max_tokens: u32,
}

impl Default for SolverCfg {
    fn default() -> Self {
        Self {
            samples_per_task: 4,
            temperature: 0.7,
            max_tokens: 2048,
        }
    }
}

#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct GeneratorCfg {
    pub providers: Vec<ProviderCfg>,
    pub new_tasks_per_day: u32,
    /// STaR-style self-generation; enable only after the first gate pass.
    pub self_generation: bool,
}

impl Default for GeneratorCfg {
    fn default() -> Self {
        Self {
            providers: Vec::new(),
            new_tasks_per_day: 40,
            self_generation: false,
        }
    }
}

#[derive(Debug, Deserialize, Clone, Default)]
#[serde(default)]
pub struct ProviderCfg {
    pub name: String,
    pub env_key: String,
    pub model: String,
    pub daily_limit: u32,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct VerificationCfg {
    pub docker_image: String,
    pub cargo_test_timeout_s: u64,
    pub run_clippy: bool,
    pub allow_reference_llm: bool,
    /// docker | native | auto (docker if available, else native with warning).
    /// native is a dev fallback without sandboxing; use docker in production.
    pub backend: String,
    /// Parallel rustc jobs for native `cargo test`. Each job can spike RAM,
    /// so keep this low on memory-constrained hosts (the overnight freeze was
    /// cargo 16-way parallelism + llama-server + desktop apps thrashing swap).
    pub cargo_jobs: u32,
    /// Extra RUSTFLAGS for native verification. debuginfo=0 and few codegen
    /// units cut per-crate memory and build time; pass/fail needs neither
    /// debug symbols nor max codegen parallelism.
    pub rustflags: String,
}

impl Default for VerificationCfg {
    fn default() -> Self {
        Self {
            docker_image: "rust:1-sandbox".into(),
            cargo_test_timeout_s: 90,
            run_clippy: true,
            allow_reference_llm: false,
            backend: "auto".into(),
            cargo_jobs: 4,
            rustflags: "-C debuginfo=0 -C codegen-units=8".into(),
        }
    }
}

#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct CuratorCfg {
    pub dedup_jaccard: f64,
    pub replay_ratio: f64,
    /// Per-domain percentage quotas of the training set.
    pub domain_caps: std::collections::BTreeMap<String, f64>,
    pub min_pass_rate: f64,
    pub max_pass_rate: f64,
}

impl Default for CuratorCfg {
    fn default() -> Self {
        Self {
            dedup_jaccard: 0.8,
            replay_ratio: 0.4,
            domain_caps: Default::default(),
            min_pass_rate: 0.15,
            max_pass_rate: 0.95,
        }
    }
}

#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct TrainingCfg {
    pub enabled: bool,
    pub train_every_iters: u32,
    /// LLaMA-Factory YAML config path.
    pub config: String,
    /// llamafactory (subprocess) | candle (TODO: bf16 LoRA student trainer)
    pub backend: String,
    pub max_consecutive_failures: u32,
}

impl Default for TrainingCfg {
    fn default() -> Self {
        Self {
            enabled: true,
            train_every_iters: 20,
            config: "configs/training/qlora_7900xtx.yaml".into(),
            backend: "llamafactory".into(),
            max_consecutive_failures: 2,
        }
    }
}

#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct GateCfg {
    pub min_gain_pass1: f64,
    pub max_regression: f64,
    /// Cap on legacy-suite tasks (0 = all). Keeps gate runs bounded.
    pub legacy_max_tasks: u32,
    pub speed: SpeedCfg,
}

impl Default for GateCfg {
    fn default() -> Self {
        Self {
            min_gain_pass1: 1.0,
            max_regression: 0.0,
            legacy_max_tasks: 0,
            speed: SpeedCfg::default(),
        }
    }
}

#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct SpeedCfg {
    pub benchmark_prompt_tokens: u32,
    pub benchmark_decode_tokens: u32,
    /// Realistic 7-8B bar is ~100-150; set 400+ only for a <=3B student.
    pub target_tok_s: f64,
}

impl Default for SpeedCfg {
    fn default() -> Self {
        Self {
            benchmark_prompt_tokens: 512,
            benchmark_decode_tokens: 256,
            target_tok_s: 100.0,
        }
    }
}

#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct LoopCfg {
    pub iterations_per_run: u32,
    pub time_budget_s: u64,
}

impl Default for LoopCfg {
    fn default() -> Self {
        Self {
            iterations_per_run: 50,
            time_budget_s: 21600,
        }
    }
}

#[derive(Debug, Deserialize, Default, Clone)]
#[serde(default)]
pub struct NotifyCfg {
    pub ntfy_topic: String,
}

pub fn load(path: Option<&str>) -> Result<Config> {
    load_dotenv();
    let default_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("configs/default.yaml");
    let base: Value = serde_yaml::from_str(
        &std::fs::read_to_string(&default_path).context("reading default config")?,
    )
    .context("parsing default config")?;

    let merged = match path {
        Some(p) => {
            let over: Value = serde_yaml::from_str(
                &std::fs::read_to_string(p)
                    .with_context(|| format!("reading override config {p}"))?,
            )?;
            deep_merge(base, over)
        }
        None => base,
    };

    let mut cfg: Config = serde_yaml::from_value(merged).context("validating config")?;
    for p in [
        &mut cfg.paths.db,
        &mut cfg.paths.workdir,
        &mut cfg.paths.models,
    ] {
        let path = Path::new(p);
        if !path.is_absolute() {
            *p = std::env::current_dir()?
                .join(path)
                .to_string_lossy()
                .into_owned();
        }
    }
    Ok(cfg)
}

fn deep_merge(base: Value, over: Value) -> Value {
    match (base, over) {
        (Value::Mapping(mut m), Value::Mapping(o)) => {
            for (k, v) in o {
                let entry = m.remove(&k).unwrap_or(Value::Null);
                m.insert(k, deep_merge(entry, v));
            }
            Value::Mapping(m)
        }
        (_, over) => over,
    }
}

/// Load KEY=VALUE pairs from .env (repo root or $SELFED_DOTENV) into the
/// process environment. Existing env vars win; comments (#) and blank lines
/// are skipped. Lets the loop pick up API keys without shell exports.
fn load_dotenv() {
    let path = std::env::var("SELFED_DOTENV").unwrap_or_else(|_| ".env".into());
    let Ok(content) = std::fs::read_to_string(&path) else {
        return;
    };
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let k = k.trim();
        let mut v = v.trim().to_string();
        // strip matching quotes
        if v.len() >= 2
            && ((v.starts_with('"') && v.ends_with('"'))
                || (v.starts_with('\'') && v.ends_with('\'')))
        {
            v = v[1..v.len() - 1].to_string();
        }
        if std::env::var(k).is_err() {
            std::env::set_var(k, v);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deep_merge_overrides_nested() {
        let base: Value = serde_yaml::from_str("a:\n  b: 1\n  c: 2\nd: 3\n").unwrap();
        let over: Value = serde_yaml::from_str("a:\n  b: 9\n").unwrap();
        let merged = deep_merge(base, over);
        assert_eq!(merged["a"]["b"].as_i64(), Some(9));
        assert_eq!(merged["a"]["c"].as_i64(), Some(2));
        assert_eq!(merged["d"].as_i64(), Some(3));
    }

    #[test]
    fn default_config_parses() {
        let cfg = load(None).expect("default config should parse");
        assert!(!cfg.engine.url.is_empty());
        assert!(cfg.paths.db.starts_with('/'));
    }
}
