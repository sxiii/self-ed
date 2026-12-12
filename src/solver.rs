//! Solver: current model attempts tasks N times; all samples are logged.

use anyhow::Result;
use lazy_parse::ResponseParts;
use serde_json::json;

use crate::config::SolverCfg;
use crate::engine::Engine;
use crate::types::{Sample, Task};

pub const SYSTEM: &str = "\
You are a precise Rust programming assistant. For each task, respond with \
exactly two sections:\n\
<rationale>\n(a short plan, 2-6 sentences)\n</rationale>\n\
<code>\n```rust\n(your complete solution)\n```\n</code>\n\
For non-code tasks, put the final answer in <code> as plain text.\n";

mod lazy_parse {
    //! Tolerant extraction of <rationale>/<code> from model output.
    use regex::Regex;
    use std::sync::OnceLock;

    pub struct ResponseParts;

    fn rationale_re() -> &'static Regex {
        static R: OnceLock<Regex> = OnceLock::new();
        R.get_or_init(|| Regex::new(r"(?s)<rationale>\s*(.*?)\s*</rationale>").unwrap())
    }

    fn code_re() -> &'static Regex {
        static R: OnceLock<Regex> = OnceLock::new();
        R.get_or_init(|| Regex::new(r"(?s)<code>\s*```?\w*\n?(.*?)\s*```\s*</code>").unwrap())
    }

    impl ResponseParts {
        pub fn parse(text: &str) -> (String, String) {
            let rationale = rationale_re()
                .captures(text)
                .map(|c| c[1].trim().to_string())
                .unwrap_or_default();
            match code_re().captures(text) {
                Some(c) => (rationale, c[1].trim().to_string()),
                None => (rationale, text.trim().to_string()),
            }
        }
    }
}

pub fn parse_response(text: &str) -> (String, String) {
    ResponseParts::parse(text)
}

pub fn solve_task(engine: &Engine, task: &Task, cfg: &SolverCfg) -> Result<Vec<Sample>> {
    let messages = json!([
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": task.prompt},
    ]);
    let mut out = Vec::new();
    for i in 0..cfg.samples_per_task {
        let res = engine.chat(messages.clone(), cfg.temperature, cfg.max_tokens)?;
        let (rationale, code) = parse_response(&res.text);
        out.push(Sample {
            task_id: task.task_id.clone(),
            sample_idx: i as i64,
            completion: res.text,
            rationale,
            code,
            prompt_tokens: res.prompt_tokens,
            latency_s: res.latency_s,
            tok_s: res.tok_s,
            passed: false,
            verifier_detail: serde_json::Value::Null,
        });
    }
    Ok(out)
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_contract() {
        let text =
            "<rationale>\nplan here\n</rationale>\n<code>\n```rust\nfn main() {}\n```\n</code>";
        let (r, c) = parse_response(text);
        assert_eq!(r, "plan here");
        assert_eq!(c, "fn main() {}");
    }

    #[test]
    fn falls_back_to_whole_text() {
        let (r, c) = parse_response("just an answer");
        assert!(r.is_empty());
        assert_eq!(c, "just an answer");
    }
}
