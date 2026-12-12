//! Task generator: free-tier LLM APIs propose tasks; a task is admitted only
//! if its verifier runs on the reference solution (verifier-first rule).

use anyhow::{Context, Result};
use serde_json::{json, Value};

use crate::config::{Config, ProviderCfg};
use crate::engine;
use crate::store::Store;
use crate::types::{day_index, TaskIn, VerifierSpec};
use crate::verifier::verify_admission;

const GEN_SYSTEM: &str = "\
You generate programming exercise tasks for training a Rust model.\n\
Output ONE task as JSON with keys:\n\
  \"domain\": \"rust_code\",\n\
  \"difficulty\": 1-5,\n\
  \"prompt\": the problem statement (self-contained, no external links),\n\
  \"reference_solution\": a complete correct Rust solution as a plain string,\n\
  \"tests\": a list of Rust integration-test files (each a full file content \
using the `solution::` API),\n\
  \"difficulty_note\": one sentence.\n\
The tests must fail on a wrong solution and pass on the reference. \
No main(); functions only. Reply with JSON only.";

pub fn generate_tasks(store: &Store, cfg: &Config) -> Result<u32> {
    let workdir = &cfg.paths.workdir;
    let target = cfg
        .generator
        .new_tasks_per_day
        .saturating_sub(store.task_count(Some("llm_api"))? as u32);
    // Local teacher (MAD-Engine, big model) first: unlimited local throughput,
    // no external quota. External providers remain the fallback.
    let teacher = engine::teacher(cfg);
    if target == 0 {
        return Ok(0);
    }
    let focus = store
        .get_state("gen_focus")
        .ok()
        .flatten()
        .unwrap_or_else(|| {
            "rust_code, ownership, traits, error handling, \
 iterators, concurrency basics"
                .into()
        });

    // Source list: local teacher first, then external API providers.
    // `None` = teacher (only present when configured).
    let mut sources: Vec<Option<&ProviderCfg>> = Vec::new();
    if teacher.is_some() {
        sources.push(None);
    }
    sources.extend(cfg.generator.providers.iter().map(Some));

    let mut admitted = 0u32;
    'providers: for provider in &sources {
        if admitted >= target {
            break;
        }
        let (name, limit) = match provider {
            None => ("teacher".to_string(), cfg.teacher.daily_limit as i64),
            Some(p) => (p.name.clone(), p.daily_limit as i64),
        };
        while admitted < target && quota_allows(store, &name, limit)? {
            let prompt = format!("Focus area: {focus}. Generate one new task.");
            let raw = match provider {
                None => {
                    let t = teacher.as_ref().expect("teacher presence checked");
                    t.chat(
                        serde_json::json!([
                            {"role": "system", "content": GEN_SYSTEM},
                            {"role": "user", "content": prompt},
                        ]),
                        1.0,
                        cfg.solver.max_tokens.max(2048),
                    )
                    .map(|r| r.text)
                    .map_err(|e| {
                        eprintln!("generator: teacher unavailable: {e:#}");
                        e
                    })
                }
                Some(p) => call_provider(p, &prompt),
            };
            let raw = match raw {
                Ok(r) => r,
                Err(_) => break 'providers, // quota or network issue: try next source
            };
            let Some(t) = parse_task(&raw) else { continue };
            let task = TaskIn {
                task_id: None,
                domain: t
                    .get("domain")
                    .and_then(Value::as_str)
                    .unwrap_or("rust_code")
                    .to_string(),
                difficulty: t.get("difficulty").and_then(Value::as_i64).unwrap_or(2),
                provenance: "llm_api".into(),
                eval_split: None,
                prompt: t["prompt"].as_str().unwrap_or_default().to_string(),
                verifier: VerifierSpec {
                    kind: "cargo_test".into(),
                    tests: t["tests"]
                        .as_array()
                        .map(|a| {
                            a.iter()
                                .filter_map(|v| v.as_str())
                                .map(String::from)
                                .collect()
                        })
                        .unwrap_or_default(),
                    reference: t["reference_solution"].as_str().map(String::from),
                    timeout_s: Some(cfg.verification.cargo_test_timeout_s),
                    extra_deps: None,
                    mem_limit: None,
                    offline: false,
                    required_facts: Vec::new(),
                    mode: None,
                    package_name: None,
                    include_ignored: false,
                    edition: None,
                },
                source_url: None,
            };
            if task.prompt.is_empty()
                || task.verifier.tests.is_empty()
                || task.verifier.reference.is_none()
            {
                continue;
            }
            // Verifier-first admission.
            let res = verify_admission(&task, cfg, workdir);
            if !res.passed {
                eprintln!(
                    "generator: rejected task (verifier failed): {}",
                    res.detail
                        .get("output_tail")
                        .and_then(Value::as_str)
                        .unwrap_or("verifier error")
                );
                let n = store.get_state_i64("gen_rejected")? + 1;
                store.set_state("gen_rejected", &n.to_string())?;
                continue;
            }
            store.add_task(&task)?;
            bump_quota(store, &name)?;
            admitted += 1;
        }
    }
    Ok(admitted)
}

/// Generate `n` fresh holdout tasks from the teacher (verifier-first).
///
/// These get `eval_split='holdout'` and provenance `holdout_gen`, so the
/// curator never admits them to the training pool — they form a clean eval set
/// that no model version has trained on. Needed because the old 8-task holdout
/// leaked into dpref_v1 (see curator holdout filter), contaminating m_v3.
pub fn generate_holdout(store: &Store, cfg: &Config, n: u32) -> Result<u32> {
    let workdir = &cfg.paths.workdir;
    let Some(teacher) = engine::teacher(cfg) else {
        anyhow::bail!("teacher not configured (set teacher.enabled + teacher.url)");
    };
    let focus = store
        .get_state("gen_focus")
        .ok()
        .flatten()
        .unwrap_or_else(|| {
            "rust_code, ownership, traits, error handling, \
 iterators, concurrency basics"
                .into()
        });

    let mut admitted = 0u32;
    let mut attempts = 0u32;
    // Bounded retries: a malformed/rejected generation costs one attempt.
    while admitted < n && attempts < n * 6 {
        attempts += 1;
        let prompt = format!("Focus area: {focus}. Generate one new task.");
        let raw = match teacher.chat(
            serde_json::json!([
                {"role": "system", "content": GEN_SYSTEM},
                {"role": "user", "content": prompt},
            ]),
            1.0,
            cfg.solver.max_tokens.max(2048),
        ) {
            Ok(r) => r.text,
            Err(e) => {
                eprintln!("gen-holdout: teacher error (attempt {attempts}): {e:#}");
                continue;
            }
        };
        let Some(t) = parse_task(&raw) else { continue };
        let task = TaskIn {
            task_id: None,
            domain: t
                .get("domain")
                .and_then(Value::as_str)
                .unwrap_or("rust_code")
                .to_string(),
            difficulty: t.get("difficulty").and_then(Value::as_i64).unwrap_or(2),
            provenance: "holdout_gen".into(),
            eval_split: Some("holdout".into()),
            prompt: t["prompt"].as_str().unwrap_or_default().to_string(),
            verifier: VerifierSpec {
                kind: "cargo_test".into(),
                tests: t["tests"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str())
                            .map(String::from)
                            .collect()
                    })
                    .unwrap_or_default(),
                reference: t["reference_solution"].as_str().map(String::from),
                timeout_s: Some(cfg.verification.cargo_test_timeout_s),
                extra_deps: None,
                mem_limit: None,
                offline: false,
                required_facts: Vec::new(),
                mode: None,
                package_name: None,
                include_ignored: false,
                edition: None,
            },
            source_url: None,
        };
        if task.prompt.is_empty()
            || task.verifier.tests.is_empty()
            || task.verifier.reference.is_none()
        {
            continue;
        }
        // Verifier-first: only admit tasks whose reference passes the tests.
        let res = verify_admission(&task, cfg, workdir);
        if !res.passed {
            continue;
        }
        store.add_task(&task)?;
        admitted += 1;
        eprintln!("gen-holdout: {admitted}/{n} admitted (attempt {attempts})");
    }
    Ok(admitted)
}

fn quota_allows(store: &Store, name: &str, limit: i64) -> Result<bool> {
    let key = format!("gen_{name}_{}", day_index());
    Ok(store.get_state_i64(&key)? < limit)
}

fn bump_quota(store: &Store, name: &str) -> Result<()> {
    let key = format!("gen_{name}_{}", day_index());
    let n = store.get_state_i64(&key)? + 1;
    store.set_state(&key, &n.to_string())
}

fn call_provider(p: &ProviderCfg, user_prompt: &str) -> Result<String> {
    let key =
        std::env::var(&p.env_key).with_context(|| format!("env var {} not set", p.env_key))?;
    let body =
        match p.name.as_str() {
            "gemini" => {
                let url = format!(
                "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent?key={}",
                p.model, key);
                let resp: Value = ureq::post(&url)
                .timeout(std::time::Duration::from_secs(120))
                .send_json(json!({
                    "contents": [{"parts": [{"text": format!("{GEN_SYSTEM}\n\n{user_prompt}")}]}],
                    "generationConfig": {"temperature": 1.0},
                }))?.into_json()?;
                Ok::<_, anyhow::Error>(
                    resp["candidates"][0]["content"]["parts"][0]["text"]
                        .as_str()
                        .unwrap_or_default()
                        .to_string(),
                )
            }
            "groq" | "openrouter" => {
                let url = if p.name == "groq" {
                    "https://api.groq.com/openai/v1/chat/completions"
                } else {
                    "https://openrouter.ai/api/v1/chat/completions"
                };
                let mut req = ureq::post(url)
                    .timeout(std::time::Duration::from_secs(120))
                    .set("Authorization", &format!("Bearer {key}"))
                    .set("Content-Type", "application/json");
                if p.name == "openrouter" {
                    req = req.set("HTTP-Referer", "https://github.com/sxiii/self-ed");
                }
                let resp: Value = req
                    .send_json(json!({
                        "model": p.model,
                        "messages": [
                            {"role": "system", "content": GEN_SYSTEM},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": 1.0,
                    }))?
                    .into_json()?;
                Ok(resp["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string())
            }
            other => anyhow::bail!("unknown provider: {other}"),
        }?;
    Ok(body)
}

fn parse_task(text: &str) -> Option<Value> {
    let start = text.find('{')?;
    let end = text.rfind('}')?;
    if start >= end {
        return None;
    }
    let v: Value = serde_json::from_str(&text[start..=end]).ok()?;
    if v.get("prompt").and_then(Value::as_str).is_some()
        && v.get("reference_solution")
            .and_then(Value::as_str)
            .is_some()
        && v.get("tests").and_then(Value::as_array).is_some()
    {
        Some(v)
    } else {
        None
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_json_from_noisy_text() {
        let text = "Here you go:\n```json\n{\"prompt\": \"p\", \"reference_solution\": \"r\", \"tests\": []}\n```";
        let v = parse_task(text).unwrap();
        assert_eq!(v["prompt"].as_str(), Some("p"));
    }

    #[test]
    fn rejects_incomplete() {
        assert!(parse_task("no json here").is_none());
        assert!(parse_task("{\"prompt\": \"p\"}").is_none());
    }
}
