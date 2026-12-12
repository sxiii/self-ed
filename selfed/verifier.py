"""Verifiers. Rust code tasks are verified by actually compiling and running
`cargo test` inside a locked-down Docker sandbox. This is the strongest link
in the loop: a task only enters the pool if its verifier runs on the reference.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

CARGO_TOML = """[package]
name = "solution"
version = "0.1.0"
edition = "2021"

[dependencies]
"""


class VerifierResult:
    def __init__(self, passed: bool, detail: dict):
        self.passed = passed
        self.detail = detail

    def to_dict(self) -> dict:
        return {"passed": self.passed, **self.detail}


def verify(task: sqlite3_row_type, sample: dict, cfg: dict,
           workdir: str) -> VerifierResult:
    """Dispatch on verifier kind. Never raises: failures are results."""
    spec = json.loads(task["verifier"]) if isinstance(task["verifier"], str) \
        else task["verifier"]
    kind = spec.get("kind")
    try:
        if kind == "cargo_test":
            return _verify_cargo(task, sample, spec, cfg, workdir)
        if kind == "exact_match":
            return _verify_exact(sample, spec)
        if kind == "doc_qa":
            return _verify_doc_qa(sample, spec)
        return VerifierResult(False, {"error": f"unknown verifier kind: {kind}"})
    except Exception as e:  # verifier crash != task failure; mark broken
        return VerifierResult(False, {"error": f"{type(e).__name__}: {e}",
                                      "verifier_crash": True})


sqlite3_row_type = object  # duck-typed rows only need ["task_id"], ["prompt"]


# --------------------------------------------------------------------------
# cargo_test: compile solution + tests in Docker, run cargo test
# --------------------------------------------------------------------------
def _verify_cargo(task, sample, spec, cfg, workdir: str) -> VerifierResult:
    code = sample.get("code") or ""
    if not code.strip():
        return VerifierResult(False, {"error": "empty code"})
    # strip accidental fences
    code = re.sub(r"^```.*\n|```$", "", code.strip(), flags=re.M).strip()

    vcfg = cfg.get("verification", {})
    image = vcfg.get("docker_image", "rust:1-sandbox")
    timeout = int(spec.get("timeout_s", vcfg.get("cargo_test_timeout_s", 90)))

    with tempfile.TemporaryDirectory(dir=workdir, prefix="cargo_") as tmp:
        proj = Path(tmp) / "proj"
        (proj / "src").mkdir(parents=True)
        (proj / "tests").mkdir()
        (proj / "Cargo.toml").write_text(CARGO_TOML + spec.get("extra_deps", ""))
        (proj / "src" / "lib.rs").write_text(code)
        for i, t in enumerate(spec.get("tests", [])):
            (proj / "tests" / f"t{i}.rs").write_text(t)
        # reference solution mode: caller may pass spec["reference"] with tests to
        # validate the verifier itself at admission time.

        script = "cp -a /work /tmp/work && cd /tmp/work && cargo test" + \
                 (" --offline" if spec.get("offline") else "")
        cmd = [
            "docker", "run", "--rm",
            "--network", "none",
            "--memory", spec.get("mem_limit", "1g"),
            "--cpus", "2",
            "--read-only", "--tmpfs", "/tmp:rw,size=512m,exec",
            "-v", f"{proj}:/work:ro,Z",
            image,
            "sh", "-c", script,
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=timeout + 30)
            stdout, rc = r.stdout + r.stderr, r.returncode
        except subprocess.TimeoutExpired:
            return VerifierResult(False, {"error": "timeout", "timeout_s": timeout})

    passed = rc == 0 and "test result: ok" in stdout
    n_failed = _count_failures(stdout)
    return VerifierResult(passed, {
        "returncode": rc,
        "n_tests_failed": n_failed,
        "output_tail": stdout[-2000:],
        "clippy": spec.get("clippy", ""),
    })


def _count_failures(stdout: str) -> int:
    m = re.search(r"test result: ok\. (\d+) passed; (\d+) failed", stdout)
    return int(m.group(2)) if m else -1


def run_clippy(code: str, spec: dict, cfg: dict, workdir: str) -> str:
    """Soft quality signal: clippy warnings on the solution (never fails a task)."""
    # Implemented as a separate docker invocation; best-effort, empty on error.
    if not cfg.get("verification", {}).get("run_clippy", True):
        return ""
    with tempfile.TemporaryDirectory(dir=workdir, prefix="clippy_") as tmp:
        proj = Path(tmp) / "proj"
        (proj / "src").mkdir(parents=True)
        (proj / "Cargo.toml").write_text(CARGO_TOML)
        (proj / "src" / "lib.rs").write_text(code)
        try:
            r = subprocess.run(
                ["docker", "run", "--rm", "--network", "none", "-v",
                 f"{proj}:/work:ro,Z", "-w", "/work",
                 cfg["verification"].get("docker_image", "rust:1-sandbox"),
                 "cargo", "clippy", "--", "-W", "clippy::all"],
                capture_output=True, text=True, timeout=120)
            return (r.stdout + r.stderr)[-1500:]
        except Exception:
            return ""


# --------------------------------------------------------------------------
# exact_match / doc_qa
# --------------------------------------------------------------------------
def _verify_exact(sample: dict, spec: dict) -> VerifierResult:
    answer = sample.get("code") or ""
    expected = str(spec.get("reference", ""))
    norm = lambda s: re.sub(r"\s+", " ", s.strip().lower().rstrip("."))
    ok = norm(answer) == norm(expected)
    # allow "contains" mode for numeric/short answers
    if not ok and spec.get("mode") == "contains" and norm(expected) in norm(answer):
        ok = True
    return VerifierResult(ok, {"expected": expected[:200],
                               "got": answer[:200]})


def _verify_doc_qa(sample: dict, spec: dict) -> VerifierResult:
    answer = (sample.get("code") or "") + " " + (sample.get("rationale") or "")
    facts = spec.get("required_facts", [])
    missing = [f for f in facts if f.lower() not in answer.lower()]
    return VerifierResult(not missing, {"missing_facts": missing})


# --------------------------------------------------------------------------
# admission: a task is only accepted if its verifier passes on the reference
# --------------------------------------------------------------------------
def verify_admission(task_dict: dict, cfg: dict, workdir: str) -> VerifierResult:
    spec = task_dict["verifier"]
    if spec.get("kind") != "cargo_test":
        return VerifierResult(True, {"skipped": "non-executable verifier"})
    fake_sample = {"code": spec.get("reference", "")}
    return _verify_cargo(None, fake_sample, spec, cfg, workdir)