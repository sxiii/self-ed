//! Inference engine: client for a llama-server (OpenAI-compatible API).
//! One server process = one resident model; the orchestrator restarts it when
//! swapping candidates (GGUF/LoRA).

use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};

use crate::config::{Config, EngineCfg};

/// Build a client for the teacher engine (e.g. MAD-Engine on another GPU/host),
/// if configured. Returns None when disabled — callers fall back to external APIs.
pub fn teacher(cfg: &Config) -> Option<Engine> {
    if !cfg.teacher.enabled || cfg.teacher.url.trim().is_empty() {
        return None;
    }
    let mut e = Engine::new(&EngineCfg {
        url: cfg.teacher.url.clone(),
        api_key: cfg.teacher.api_key.clone(),
        context: 0,
    });
    e.no_think = true; // teachers reason best with thinking off for structured output
    Some(e)
}

pub struct Engine {
    url: String,
    api_key: String,
    timeout_s: u64,
    /// Send `chat_template_kwargs.enable_thinking=false` (reasoning models
    /// like MAD-Engine's Qwen4 otherwise spend the budget on reasoning_content
    /// and can return empty `content`).
    no_think: bool,
}

#[allow(dead_code)]
pub struct ChatResult {
    pub text: String,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub latency_s: f64,
    pub tok_s: f64,
}

impl Engine {
    pub fn new(cfg: &EngineCfg) -> Self {
        Self {
            url: cfg.url.trim_end_matches('/').to_string(),
            api_key: cfg.api_key.clone(),
            timeout_s: 600,
            no_think: false,
        }
    }

    pub fn healthy(&self) -> bool {
        ureq::get(&format!("{}/health", self.url))
            .timeout(std::time::Duration::from_secs(5))
            .call()
            .is_ok()
    }

    pub fn chat(&self, messages: Value, temperature: f64, max_tokens: u32) -> Result<ChatResult> {
        let mut body = json!({
            "messages": messages,
            "temperature": temperature,
            "n_predict": max_tokens,
            "stream": false,
            "cache_prompt": true,
        });
        if self.no_think {
            body["chat_template_kwargs"] = json!({"enable_thinking": false});
        }
        let mut req = ureq::post(&format!("{}/v1/chat/completions", self.url))
            .timeout(std::time::Duration::from_secs(self.timeout_s))
            .set("Content-Type", "application/json");
        if !self.api_key.is_empty() {
            req = req.set("Authorization", &format!("Bearer {}", self.api_key));
        }
        let t0 = Instant::now();
        let resp = req
            .send_json(body)
            .map_err(|e| anyhow!("llama-server unreachable or errored: {e}"))?;
        let latency = t0.elapsed().as_secs_f64();
        let data: Value = resp.into_json().context("parsing llama-server response")?;
        let text = data["choices"][0]["message"]["content"]
            .as_str()
            .ok_or_else(|| anyhow!("no content in response: {data}"))?
            .to_string();
        let usage = &data["usage"];
        let prompt_tokens = usage["prompt_tokens"].as_i64().unwrap_or(0);
        let completion_tokens = usage["completion_tokens"].as_i64().unwrap_or(0);
        Ok(ChatResult {
            text,
            prompt_tokens,
            completion_tokens,
            latency_s: latency,
            tok_s: if latency > 0.0 && completion_tokens > 0 {
                completion_tokens as f64 / latency
            } else {
                0.0
            },
        })
    }

    /// Fixed-work benchmark for the speed gate.
    pub fn benchmark_decode(&self, prompt_tokens: u32, decode_tokens: u32) -> Result<Value> {
        let unit = "Explain in detail how ownership and borrowing work in Rust, \
                    with examples. ";
        let reps = (prompt_tokens as usize / unit.len()).max(4);
        let text = unit.repeat(reps);
        let t0 = Instant::now();
        let out = self.chat(
            json!([{"role": "user", "content": text}]),
            0.0,
            decode_tokens,
        )?;
        let elapsed = t0.elapsed().as_secs_f64();
        Ok(json!({
            "prompt_tok_s": if elapsed > 0.0 { out.prompt_tokens as f64 / elapsed } else { 0.0 },
            "decode_tok_s": out.tok_s,
            "elapsed_s": elapsed,
        }))
    }
}
