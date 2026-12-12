//! Core data types shared across modules.

#![allow(dead_code)]

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Task as provided by seeds/generator before insertion.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskIn {
    pub task_id: Option<String>,
    pub domain: String,
    #[serde(default = "default_difficulty")]
    pub difficulty: i64,
    pub provenance: String,
    pub eval_split: Option<String>,
    pub prompt: String,
    pub verifier: VerifierSpec,
    #[serde(default)]
    pub source_url: Option<String>,
}

fn default_difficulty() -> i64 {
    1
}

/// Verifier specification stored as JSON in the tasks table.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifierSpec {
    /// cargo_test | exact_match | doc_qa
    pub kind: String,
    #[serde(default)]
    pub tests: Vec<String>,
    #[serde(default)]
    pub reference: Option<String>,
    #[serde(default)]
    pub timeout_s: Option<u64>,
    #[serde(default)]
    pub extra_deps: Option<String>,
    #[serde(default)]
    pub mem_limit: Option<String>,
    #[serde(default)]
    pub offline: bool,
    /// doc_qa: facts the answer must contain.
    #[serde(default)]
    pub required_facts: Vec<String>,
    /// exact_match: "contains" for substring mode.
    #[serde(default)]
    pub mode: Option<String>,
    /// cargo_test: crate/package name the tests import (default "solution").
    #[serde(default)]
    pub package_name: Option<String>,
    /// cargo_test: run #[ignore]d tests too (Exercism marks them ignored).
    #[serde(default)]
    pub include_ignored: bool,
    /// cargo_test: edition override (default 2021).
    #[serde(default)]
    pub edition: Option<String>,
}

/// A task row from the store.
#[derive(Debug, Clone)]
pub struct Task {
    pub rowid: i64,
    pub task_id: String,
    pub domain: String,
    pub difficulty: i64,
    pub provenance: String,
    pub eval_split: Option<String>,
    pub prompt: String,
    pub verifier: VerifierSpec,
    #[allow(dead_code)]
    pub source_url: Option<String>,
    pub status: String,
    #[allow(dead_code)]
    pub created_at: f64,
}

/// A solver attempt plus its verifier verdict.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct Trajectory {
    pub id: i64,
    pub task_id: String,
    pub model_version: String,
    pub sample_idx: i64,
    pub prompt_tokens: Option<i64>,
    pub completion: String,
    pub rationale: Option<String>,
    pub code: Option<String>,
    pub latency_s: f64,
    pub tok_s: f64,
    pub passed: bool,
    pub verifier_detail: Value,
    pub curated: bool,
    pub created_at: f64,
    /// Joined from tasks (curated_trajectories only).
    pub domain: Option<String>,
}

/// One solver sample before verification.
#[derive(Debug, Clone)]
pub struct Sample {
    pub task_id: String,
    pub sample_idx: i64,
    pub completion: String,
    pub rationale: String,
    pub code: String,
    pub prompt_tokens: i64,
    pub latency_s: f64,
    pub tok_s: f64,
    pub passed: bool,
    pub verifier_detail: Value,
}

#[derive(Debug, Clone)]
pub struct VerifierResult {
    pub passed: bool,
    pub detail: Value,
}

impl VerifierResult {
    pub fn new(passed: bool, detail: Value) -> Self {
        Self { passed, detail }
    }
}

pub fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Day index (UTC) for daily quota keys.
pub fn day_index() -> i64 {
    (now() / 86400.0) as i64
}
