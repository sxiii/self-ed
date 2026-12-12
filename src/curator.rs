//! Data curator: filters verified trajectories (STaR-style), dedups with
//! MinHash, applies domain quotas, mixes replay from history, and emits a
//! LLaMA-Factory ShareGPT dataset.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::Result;
use blake2::{Blake2b512, Digest};

use crate::config::Config;
use crate::store::Store;

// ---------------------------------------------------------------- MinHash --

fn shingles(text: &str, k: usize) -> BTreeSet<String> {
    let toks: Vec<&str> = text.split_whitespace().collect();
    if toks.is_empty() {
        return BTreeSet::new();
    }
    (0..toks.len().saturating_sub(k - 1))
        .map(|i| toks[i..i + k].join(" "))
        .collect()
}

fn minhash(sh: &BTreeSet<String>) -> Vec<u64> {
    (0..64u64)
        .map(|i| {
            sh.iter()
                .map(|s| {
                    let mut h = Blake2b512::new();
                    h.update(s.as_bytes());
                    h.update(i.to_be_bytes());
                    let d = h.finalize();
                    u64::from_be_bytes(d[..8].try_into().unwrap())
                })
                .min()
                .unwrap_or(0)
        })
        .collect()
}

fn jaccard_mh(a: &[u64], b: &[u64]) -> f64 {
    a.iter().zip(b).filter(|(x, y)| x == y).count() as f64 / a.len() as f64
}

// ---------------------------------------------------------------- curate ---

/// Mark trajectories `curated=1` that enter the training pool. Returns ids.
pub fn curate(store: &Store, cfg: &Config) -> Result<Vec<i64>> {
    let threshold = cfg.curator.dedup_jaccard;
    let min_rate = cfg.curator.min_pass_rate;
    let max_rate = cfg.curator.max_pass_rate;

    // Candidate tasks: active tasks with >=1 passing trajectory.
    let mut stmt = store.db.prepare(
        "SELECT DISTINCT t.task_id FROM tasks t \
         JOIN trajectories tr ON tr.task_id = t.task_id \
         WHERE t.status='active' AND tr.passed=1",
    )?;
    let task_ids: Vec<String> = stmt
        .query_map([], |r| r.get(0))?
        .filter_map(|r| r.ok())
        .collect();

    // Keep best passing trajectory per task, filtered by pass rate.
    let mut kept: Vec<(String, crate::types::Trajectory)> = Vec::new();
    for task_id in &task_ids {
        let (n, p) = store.solve_stats(task_id)?;
        let rate = if n > 0 { p as f64 / n as f64 } else { 0.0 };
        if rate < min_rate || rate > max_rate {
            continue;
        }
        let mut trajs: Vec<_> = store
            .trajectories_for(task_id)?
            .into_iter()
            .filter(|t| t.passed)
            .collect();
        // Prefer: has rationale, then shortest (fewest prompt tokens).
        trajs.sort_by_key(|t| {
            (
                !t.rationale.as_deref().unwrap_or("").is_empty(),
                t.prompt_tokens.unwrap_or(i64::MAX),
            )
        });
        if let Some(best) = trajs.first() {
            kept.push((task_id.clone(), best.clone()));
        }
    }

    // Dedup via MinHash.
    let mut seen: Vec<Vec<u64>> = Vec::new();
    let mut chosen_ids = Vec::new();
    for (_, tr) in &kept {
        let text = format!(
            "{} {}",
            tr.code.as_deref().unwrap_or(""),
            tr.rationale.as_deref().unwrap_or("")
        );
        let mh = minhash(&shingles(&text, 5));
        if seen.iter().any(|s| jaccard_mh(&mh, s) >= threshold) {
            continue;
        }
        seen.push(mh);
        chosen_ids.push(tr.id);
    }

    store.mark_curated(&chosen_ids)?;
    eprintln!(
        "curator: kept {} trajectories (from {} candidates)",
        chosen_ids.len(),
        kept.len()
    );
    Ok(chosen_ids)
}

// -------------------------------------------------------- dataset builder --

/// Build the training dataset (new + replay). Returns (version, path, n).
pub fn build_dataset(store: &Store, cfg: &Config) -> Result<(String, String, i64)> {
    let replay_ratio = cfg.curator.replay_ratio;
    let pool = store.curated_trajectories()?;

    // Group by domain.
    let mut by_domain: BTreeMap<String, Vec<crate::types::Trajectory>> = BTreeMap::new();
    for t in &pool {
        by_domain
            .entry(t.domain.clone().unwrap_or_else(|| "rust_code".into()))
            .or_default()
            .push(t.clone());
    }

    let total_target = pool.len() as i64;
    let replay_n = (total_target as f64 * replay_ratio / (1.0 - replay_ratio)) as i64;

    // Replay pool: oldest curated trajectories.
    let mut stmt = store.db.prepare(
        "SELECT t.id, t.task_id, t.model_version, t.sample_idx, t.prompt_tokens, \
         t.completion, t.rationale, t.code, t.latency_s, t.tok_s, t.passed, \
         t.verifier_detail, t.curated, t.created_at, d.domain \
         FROM trajectories t JOIN tasks d ON t.task_id = d.task_id \
         WHERE t.curated=1 AND t.passed=1 ORDER BY t.created_at ASC LIMIT ?1",
    )?;
    let replay_pool: Vec<crate::types::Trajectory> = stmt
        .query_map([replay_n], |r| {
            Ok(crate::types::Trajectory {
                id: r.get(0)?,
                task_id: r.get(1)?,
                model_version: r.get(2)?,
                sample_idx: r.get(3)?,
                prompt_tokens: r.get(4)?,
                completion: r.get(5)?,
                rationale: r.get(6)?,
                code: r.get(7)?,
                latency_s: r.get(8)?,
                tok_s: r.get(9)?,
                passed: r.get::<_, i32>(10)? != 0,
                verifier_detail: serde_json::from_str(&r.get::<_, String>(11)?)
                    .unwrap_or(serde_json::Value::Null),
                curated: r.get::<_, i32>(12)? != 0,
                created_at: r.get(13)?,
                domain: r.get(14)?,
            })
        })?
        .filter_map(|r| r.ok())
        .collect();

    let mut examples: Vec<serde_json::Value> = Vec::new();
    let mut task_ids: BTreeSet<String> = BTreeSet::new();

    // New examples with domain quotas.
    for (domain, trajs) in &by_domain {
        let share = cfg
            .curator
            .domain_caps
            .get(domain)
            .copied()
            .unwrap_or(100.0)
            / 100.0;
        let quota = ((total_target as f64 * share) as i64).max(1);
        for tr in trajs.iter().take(quota as usize) {
            let prompt = store.task_prompt(&tr.task_id)?.unwrap_or_default();
            examples.push(json_conversation(&prompt, &tr.completion));
            task_ids.insert(tr.task_id.clone());
        }
    }

    // Replay: older examples not already in the new set.
    let mut replayed = 0;
    for tr in &replay_pool {
        if task_ids.contains(&tr.task_id) {
            continue;
        }
        let prompt = store.task_prompt(&tr.task_id)?.unwrap_or_default();
        examples.push(json_conversation(&prompt, &tr.completion));
        task_ids.insert(tr.task_id.clone());
        replayed += 1;
    }

    let version = store.next_version_id("ds_")?;
    let path = format!("{}/{}.jsonl", cfg.paths.workdir, version);
    std::fs::create_dir_all(&cfg.paths.workdir)?;
    let mut file = std::fs::File::create(&path)?;
    use std::io::Write;
    for ex in &examples {
        writeln!(file, "{}", serde_json::to_string(ex)?)?;
    }

    let ids: Vec<String> = task_ids.into_iter().collect();
    store.add_dataset(&version, &path, examples.len() as i64, replay_ratio, &ids)?;
    eprintln!(
        "curator: dataset {version}: {} examples ({} new + {} replay) -> {}",
        examples.len(),
        examples.len() - replayed,
        replayed,
        path
    );
    Ok((version, path, examples.len() as i64))
}

fn json_conversation(prompt: &str, completion: &str) -> serde_json::Value {
    serde_json::json!({
        "conversations": [
            {"from": "human", "value": prompt},
            {"from": "gpt", "value": completion},
        ]
    })
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shingles_and_jaccard() {
        let a = shingles("the quick brown fox jumps", 3);
        let b = shingles("the quick brown fox leaps", 3);
        assert!(!a.is_empty() && !b.is_empty());
        let j = jaccard_mh(&minhash(&a), &minhash(&b));
        assert!(j > 0.0 && j < 1.0);
        // identical text -> jaccard 1.0
        let j2 = jaccard_mh(&minhash(&a), &minhash(&a));
        assert!((j2 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn curate_filters_by_pass_rate_and_dedups() {
        let dir = std::env::temp_dir().join(format!("selfed_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let store = Store::open(&dir.join("t.sqlite").to_string_lossy()).unwrap();
        let cfg = Config::default();

        // task A: 2/4 pass (kept). task B: 4/4 pass (dropped: > max_rate).
        // task C: duplicate code of A (deduped).
        for (tid, npass, ntot, code) in [
            ("t_a", 2, 4, "pub fn a() -> i32 { 1 } // distinct alpha"),
            ("t_b", 4, 4, "pub fn b() -> i32 { 2 } // distinct beta"),
            ("t_c", 1, 2, "pub fn a() -> i32 { 1 } // distinct alpha"),
        ] {
            store
                .add_task(&crate::types::TaskIn {
                    task_id: Some(tid.into()),
                    domain: "rust_code".into(),
                    difficulty: 1,
                    provenance: "seed".into(),
                    eval_split: None,
                    prompt: format!("prompt {tid}"),
                    verifier: crate::types::VerifierSpec {
                        kind: "exact_match".into(),
                        tests: vec![],
                        reference: None,
                        timeout_s: None,
                        extra_deps: None,
                        mem_limit: None,
                        offline: false,
                        required_facts: vec![],
                        mode: None,
                        package_name: None,
                        include_ignored: false,
                        edition: None,
                    },
                    source_url: None,
                })
                .unwrap();
            for i in 0..ntot {
                store
                    .add_trajectory(
                        tid,
                        "base",
                        i,
                        Some(10),
                        "completion",
                        Some("rationale"),
                        Some(code),
                        1.0,
                        10.0,
                        (i as i64) < npass,
                        &serde_json::json!({}),
                    )
                    .unwrap();
            }
        }

        let ids = curate(&store, &cfg).unwrap();
        assert_eq!(ids.len(), 1, "only task A survives filtering+dedup");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
