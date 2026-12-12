//! Mock inference server for dry-runs without a GPU.
//!
//! Serves the llama-server OpenAI-compatible endpoints and answers each task
//! with its reference solution (wrapped in the solver's response contract)
//! with probability `pass_rate`, otherwise with code that fails to compile.
//! This exercises the full loop (solve -> verify -> curate -> dataset) with
//! real verification, minus the model.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use serde_json::{json, Value};

use crate::store::Store;

pub struct MockServer {
    port: u16,
    tasks: Arc<Vec<(String, String)>>, // (prompt, reference solution)
    pass_rate: f64,
    counter: Arc<AtomicU64>,
}

impl MockServer {
    pub fn from_store(store: &Store, port: u16, pass_rate: f64) -> Result<Self> {
        let mut tasks = Vec::new();
        for t in store.tasks(None, None, None)? {
            if t.verifier.kind == "cargo_test" {
                if let Some(reference) = &t.verifier.reference {
                    tasks.push((t.prompt.clone(), reference.clone()));
                }
            }
        }
        eprintln!(
            "mock-server: loaded {} verifiable tasks (pass_rate={pass_rate})",
            tasks.len()
        );
        Ok(Self {
            port,
            tasks: Arc::new(tasks),
            pass_rate,
            counter: Arc::new(AtomicU64::new(
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(42),
            )),
        })
    }

    pub fn run(self) -> Result<()> {
        let listener = TcpListener::bind(("127.0.0.1", self.port))?;
        eprintln!("mock-server: listening on 127.0.0.1:{}", self.port);
        for stream in listener.incoming() {
            match stream {
                Ok(stream) => {
                    let tasks = Arc::clone(&self.tasks);
                    let pass_rate = self.pass_rate;
                    let counter = Arc::clone(&self.counter);
                    std::thread::spawn(move || {
                        let _ = handle_connection(stream, &tasks, pass_rate, &counter);
                    });
                }
                Err(e) => eprintln!("mock-server: accept error: {e}"),
            }
        }
        Ok(())
    }
}

fn next_rand(counter: &AtomicU64) -> f64 {
    // xorshift64*
    let mut x = counter
        .fetch_add(1, Ordering::Relaxed)
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    x = x.wrapping_mul(0x2545F4914F6CDD1D);
    ((x >> 11) as f64) / ((1u64 << 53) as f64)
}

fn handle_connection<S: Read + Write>(
    mut stream: S,
    tasks: &[(String, String)],
    pass_rate: f64,
    counter: &AtomicU64,
) -> Result<()> {
    // Read headers until \r\n\r\n
    let mut header_buf = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        if stream.read(&mut byte)? == 0 {
            return Ok(());
        }
        header_buf.push(byte[0]);
        if header_buf.ends_with(b"\r\n\r\n") {
            break;
        }
        if header_buf.len() > 65536 {
            return Ok(());
        }
    }
    let headers = String::from_utf8_lossy(&header_buf).to_string();
    let content_length = headers
        .lines()
        .find_map(|l| {
            let (k, v) = l.split_once(':')?;
            if k.trim().eq_ignore_ascii_case("content-length") {
                v.trim().parse::<usize>().ok()
            } else {
                None
            }
        })
        .unwrap_or(0);

    let mut body = vec![0u8; content_length];
    stream.read_exact(&mut body)?;

    let path = headers
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .unwrap_or("/");

    let (status, response) = if path == "/health" {
        (200, json!({"status": "ok"}))
    } else if path.contains("/v1/chat/completions") {
        complete(&body, tasks, pass_rate, counter)?
    } else {
        (404, json!({"error": "not found"}))
    };

    let body_str = serde_json::to_string(&response)?;
    let http = format!(
        "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body_str}",
        body_str.len()
    );
    stream.write_all(http.as_bytes())?;
    stream.flush()?;
    Ok(())
}

fn complete(
    body: &[u8],
    tasks: &[(String, String)],
    pass_rate: f64,
    counter: &AtomicU64,
) -> Result<(u16, Value)> {
    let req: Value = serde_json::from_slice(body)?;
    let user_msg = req["messages"]
        .as_array()
        .and_then(|m| m.iter().rev().find(|m| m["role"] == "user"))
        .and_then(|m| m["content"].as_str())
        .unwrap_or("");

    let r = next_rand(counter);
    let found = tasks.iter().find(|(prompt, _)| prompt == user_msg);

    let completion = match found {
        Some((_, reference)) if r < pass_rate => {
            format!(
                "<rationale>\nI will implement the requested function \
carefully, matching the required signature and edge cases.\n</rationale>\n\
<code>\n```rust\n{reference}```\n</code>"
            )
        }
        _ => "<rationale>\nAttempted but uncertain about the API.\n</rationale>\n\
<code>\n```rust\npub fn mock_broken_attempt() -> i32 { \"this does not compile\" }\n```\n</code>"
            .to_string(),
    };

    let prompt_tokens = (user_msg.len() / 4) as i64;
    let completion_tokens = (completion.len() / 4) as i64;
    Ok((
        200,
        json!({
            "id": "mock-1",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant",
                        "content": completion}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": prompt_tokens,
                      "completion_tokens": completion_tokens,
                      "total_tokens": prompt_tokens + completion_tokens},
        }),
    ))
}
