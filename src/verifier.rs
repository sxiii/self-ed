//! Verifiers. Rust code tasks are verified by compiling and running
//! `cargo test` inside a locked-down Docker sandbox (no network, read-only
//! rootfs, tmpfs build dir, mem/cpu/time limits). Verifier-first admission:
//! a task only enters the pool if its verifier passes on the reference.

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::Result;
use serde_json::{json, Value};

use crate::config::Config;
use crate::types::{Sample, Task, TaskIn, VerifierResult, VerifierSpec};

/// Run a command with a hard timeout; kills it on expiry.
fn run_cmd_with_timeout(
    mut cmd: Command,
    timeout: Duration,
) -> std::io::Result<std::process::Output> {
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let start = Instant::now();
    loop {
        match child.try_wait()? {
            Some(_status) => {
                let mut stdout = Vec::new();
                let mut stderr = Vec::new();
                if let Some(mut out) = child.stdout.take() {
                    use std::io::Read;
                    let _ = out.read_to_end(&mut stdout);
                }
                if let Some(mut err) = child.stderr.take() {
                    use std::io::Read;
                    let _ = err.read_to_end(&mut stderr);
                }
                return Ok(std::process::Output {
                    status: child.wait()?,
                    stdout,
                    stderr,
                });
            }
            None => {
                if start.elapsed() > timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        "command timed out",
                    ));
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }
}

fn run_with_timeout(
    program: &str,
    args: &[&str],
    timeout: Duration,
) -> std::io::Result<std::process::Output> {
    let mut cmd = Command::new(program);
    cmd.args(args);
    run_cmd_with_timeout(cmd, timeout)
}

pub fn verify(task: &Task, sample: &Sample, cfg: &Config, workdir: &str) -> VerifierResult {
    let spec = &task.verifier;
    let result = match spec.kind.as_str() {
        "cargo_test" => verify_cargo(sample, spec, cfg, workdir),
        "exact_match" => verify_exact(sample, spec),
        "doc_qa" => verify_doc_qa(sample, spec),
        other => Ok(VerifierResult::new(
            false,
            json!({"error": format!("unknown verifier kind: {other}")}),
        )),
    };
    match result {
        Ok(r) => r,
        Err(e) => VerifierResult::new(
            false,
            json!({
                "error": format!("{e:#}"), "verifier_crash": true,
            }),
        ),
    }
}

/// Admission check: verifier must pass on the task's reference solution.
pub fn verify_admission(t: &TaskIn, cfg: &Config, workdir: &str) -> VerifierResult {
    if t.verifier.kind != "cargo_test" {
        return VerifierResult::new(true, json!({"skipped": "non-executable verifier"}));
    }
    let reference = t.verifier.reference.clone().unwrap_or_default();
    let sample = Sample {
        task_id: String::new(),
        sample_idx: -1,
        completion: String::new(),
        rationale: String::new(),
        code: reference,
        prompt_tokens: 0,
        latency_s: 0.0,
        tok_s: 0.0,
        passed: false,
        verifier_detail: Value::Null,
    };
    match verify_cargo(&sample, &t.verifier, cfg, workdir) {
        Ok(r) => r,
        Err(e) => VerifierResult::new(false, json!({"error": format!("{e:#}")})),
    }
}

fn verify_cargo(
    sample: &Sample,
    spec: &VerifierSpec,
    cfg: &Config,
    workdir: &str,
) -> Result<VerifierResult> {
    let code = strip_fences(sample.code.trim());
    if code.is_empty() {
        return Ok(VerifierResult::new(false, json!({"error": "empty code"})));
    }
    let timeout = Duration::from_secs(
        spec.timeout_s
            .unwrap_or(cfg.verification.cargo_test_timeout_s)
            + 30,
    );
    let mem = spec.mem_limit.as_deref().unwrap_or("1g");
    let pkg = spec.package_name.as_deref().unwrap_or("solution");
    let edition = spec.edition.as_deref().unwrap_or("2021");

    let dir = tempfile_dir(workdir, "cargo_")?;
    let proj = dir.join("proj");
    std::fs::create_dir_all(proj.join("src"))?;
    std::fs::create_dir_all(proj.join("tests"))?;
    std::fs::write(proj.join("Cargo.toml"),
                   format!("[package]\nname = \"{pkg}\"\nversion = \"0.1.0\"\nedition = \"{edition}\"\n\n[dependencies]\n{}",
                           spec.extra_deps.as_deref().unwrap_or("")))?;
    std::fs::write(proj.join("src/lib.rs"), &code)?;
    for (i, t) in spec.tests.iter().enumerate() {
        std::fs::write(proj.join("tests").join(format!("t{i}.rs")), t)?;
    }

    let output = match resolve_backend(cfg) {
        "docker" => {
            let image = &cfg.verification.docker_image;
            let mut test_cmd = String::from("cargo test");
            if spec.include_ignored {
                test_cmd.push_str(" -- --include-ignored");
            }
            if spec.offline {
                test_cmd.push_str(" --offline");
            }
            let script = format!("cp -a /work /tmp/work && cd /tmp/work && {test_cmd}");
            let volume = format!("{}:/work:ro,Z", proj.display());
            let args: Vec<&str> = vec![
                "run",
                "--rm",
                "--network",
                "none",
                "--memory",
                mem,
                "--cpus",
                "2",
                "--read-only",
                "--tmpfs",
                "/tmp:rw,size=512m,exec",
                "-v",
                volume.as_str(),
                image.as_str(),
                "sh",
                "-c",
                script.as_str(),
            ];
            run_with_timeout("docker", &args, timeout)
        }
        _ => {
            // native: unsandboxed dev fallback. Cap parallelism and trim
            // codegen to keep RAM bounded on memory-constrained hosts.
            let jobs = cfg.verification.cargo_jobs.to_string();
            let mut args: Vec<&str> = vec!["test", "--jobs", jobs.as_str()];
            if spec.include_ignored {
                args.push("--");
                args.push("--include-ignored");
            }
            let mut cmd = std::process::Command::new("cargo");
            cmd.args(&args)
                .current_dir(&proj)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            if !cfg.verification.rustflags.trim().is_empty() {
                cmd.env("RUSTFLAGS", cfg.verification.rustflags.trim());
            }
            run_cmd_with_timeout(cmd, timeout)
        }
    };
    let _ = std::fs::remove_dir_all(&dir);

    let output = output.map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    stdout.push_str(&String::from_utf8_lossy(&output.stderr));
    let passed = output.status.success() && stdout.contains("test result: ok");
    Ok(VerifierResult::new(
        passed,
        json!({
            "returncode": output.status.code(),
            "backend": resolve_backend(cfg),
            "output_tail": tail(&stdout, 2000),
        }),
    ))
}

/// docker | native — resolved from config (with `auto` probing docker).
fn resolve_backend(cfg: &Config) -> &'static str {
    match cfg.verification.backend.as_str() {
        "docker" => "docker",
        "native" => "native",
        _ => {
            if docker_available() {
                "docker"
            } else {
                "native"
            }
        }
    }
}

fn docker_available() -> bool {
    std::process::Command::new("docker")
        .arg("info")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn verify_exact(sample: &Sample, spec: &VerifierSpec) -> Result<VerifierResult> {
    let answer = &sample.code;
    let expected = spec.reference.as_deref().unwrap_or("");
    let norm = |s: &str| {
        let re = regex::Regex::new(r"\s+").unwrap();
        re.replace_all(s.trim(), " ")
            .to_lowercase()
            .trim_end_matches('.')
            .trim()
            .to_string()
    };
    let ok = norm(answer) == norm(expected)
        || (spec.mode.as_deref() == Some("contains") && norm(answer).contains(&norm(expected)));
    Ok(VerifierResult::new(
        ok,
        json!({
            "expected": tail(expected, 200), "got": tail(answer, 200),
        }),
    ))
}

fn verify_doc_qa(sample: &Sample, spec: &VerifierSpec) -> Result<VerifierResult> {
    let answer = format!("{} {}", sample.code, sample.rationale).to_lowercase();
    let missing: Vec<&String> = spec
        .required_facts
        .iter()
        .filter(|f| !answer.contains(&f.to_lowercase()))
        .collect();
    Ok(VerifierResult::new(
        missing.is_empty(),
        json!({"missing_facts": missing}),
    ))
}

fn strip_fences(code: &str) -> String {
    let re = regex::Regex::new(r"(?m)^```.*$").unwrap();
    re.replace_all(code, "").trim().to_string()
}

fn tail(s: &str, n: usize) -> String {
    if s.len() <= n {
        s.to_string()
    } else {
        s[s.len() - n..].to_string()
    }
}

fn tempfile_dir(workdir: &str, prefix: &str) -> Result<std::path::PathBuf> {
    std::fs::create_dir_all(workdir)?;
    let dir = std::env::temp_dir()
        .join(workdir)
        .join(format!("{prefix}{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Sample, VerifierSpec};

    fn sample(code: &str) -> Sample {
        Sample {
            task_id: "t".into(),
            sample_idx: 0,
            completion: String::new(),
            rationale: String::new(),
            code: code.into(),
            prompt_tokens: 0,
            latency_s: 0.0,
            tok_s: 0.0,
            passed: false,
            verifier_detail: serde_json::Value::Null,
        }
    }

    #[test]
    fn exact_match_normalizes() {
        let spec = VerifierSpec {
            kind: "exact_match".into(),
            tests: vec![],
            reference: Some("42".into()),
            timeout_s: None,
            extra_deps: None,
            mem_limit: None,
            offline: false,
            required_facts: vec![],
            mode: None,
            package_name: None,
            include_ignored: false,
            edition: None,
        };
        assert!(verify_exact(&sample(" 42. "), &spec).unwrap().passed);
        assert!(!verify_exact(&sample("43"), &spec).unwrap().passed);
    }

    #[test]
    fn doc_qa_checks_facts() {
        let spec = VerifierSpec {
            kind: "doc_qa".into(),
            tests: vec![],
            reference: None,
            timeout_s: None,
            extra_deps: None,
            mem_limit: None,
            offline: false,
            required_facts: vec!["ownership".into(), "borrow".into()],
            mode: None,
            package_name: None,
            include_ignored: false,
            edition: None,
        };
        let mut s = sample("Rust has ownership and borrowing rules");
        s.rationale = "it covers both".into();
        assert!(verify_doc_qa(&s, &spec).unwrap().passed);
        let s2 = sample("only ownership here");
        assert!(!verify_doc_qa(&s2, &spec).unwrap().passed);
    }
}
