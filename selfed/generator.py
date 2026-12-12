"""Task generator: proposes tasks via free-tier LLM APIs (optional) and
admits them only if the verifier runs on the reference solution.

Also supports STaR-style self-generation (current model proposes variants of
tasks it solved), gated behind config `generator.self_generation`.
"""
from __future__ import annotations

import json
import logging
import time

import requests

from . import verifier
from .config import env
from .store import Store

log = logging.getLogger(__name__)

GEN_SYSTEM = (
    "You generate programming exercise tasks for training a Rust model.\n"
    "Output ONE task as JSON with keys:\n"
    '  "domain": "rust_code",\n'
    '  "difficulty": 1-5,\n'
    '  "prompt": the problem statement (self-contained, no external links),\n'
    '  "reference_solution": a complete correct Rust solution as a plain string,\n'
    '  "tests": a list of Rust integration-test files (each a full file content '
    "using the `solution::` API),\n"
    '  "difficulty_note": one sentence.\n'
    "The tests must fail on a wrong solution and pass on the reference. "
    "No main(); functions only. Reply with JSON only."
)

ENDPOINTS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/models/"
              "{model}:generateContent",
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
}


class QuotaExceeded(Exception):
    pass


def _call_provider(provider: dict, user_prompt: str) -> str:
    key = env(provider["env_key"])
    if not key:
        raise QuotaExceeded(f"no key for {provider['name']}")
    name = provider["name"]
    model = provider["model"]
    if name == "gemini":
        url = ENDPOINTS[name].format(model=model)
        r = requests.post(url, params={"key": key}, json={
            "contents": [{"parts": [{"text": GEN_SYSTEM + "\n\n" + user_prompt}]}],
            "generationConfig": {"temperature": 1.0},
        }, timeout=120)
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    url = ENDPOINTS[name]
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    if name == "openrouter":
        headers["HTTP-Referer"] = "https://github.com/sxiii/self-ed"
    r = requests.post(url, headers=headers, json={
        "model": model,
        "messages": [{"role": "system", "content": GEN_SYSTEM},
                     {"role": "user", "content": user_prompt}],
        "temperature": 1.0,
    }, timeout=120)
    if r.status_code == 429:
        raise QuotaExceeded(f"{name}: rate limited")
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def _parse_task(text: str) -> dict | None:
    m = json_search(text)
    if not m:
        return None
    try:
        t = json.loads(m)
    except json.JSONDecodeError:
        return None
    if not all(k in t for k in ("prompt", "reference_solution", "tests")):
        return None
    return t


def json_search(text: str) -> str | None:
    start = text.find("{")
    end = text.rfind("}")
    return text[start:end + 1] if 0 <= start < end else None


def _quota_allows(store: Store, provider: dict) -> bool:
    day = time.strftime("%Y-%m-%d")
    key = f"gen_{provider['name']}_{day}"
    used = int(store.get_state(key, "0"))
    return used < int(provider.get("daily_limit", 100))


def _bump(store: Store, provider: dict):
    day = time.strftime("%Y-%m-%d")
    key = f"gen_{provider['name']}_{day}"
    store.set_state(key, int(store.get_state(key, "0")) + 1)


def generate_tasks(store: Store, cfg: dict) -> int:
    """Generate + admit tasks. Returns number admitted. Fails soft."""
    gcfg = cfg["generator"]
    workdir = cfg["paths"]["workdir"]
    admitted = 0
    target = min(int(gcfg.get("new_tasks_per_day", 40)),
                 max(0, int(gcfg["new_tasks_per_day"]) -
                     store.task_count(provenance="llm_api")))
    domains_hint = store.get_state("gen_focus", "rust_code, ownership, traits, "
                                   "error handling, iterators, concurrency basics")
    for provider in gcfg.get("providers", []):
        if admitted >= target:
            break
        while admitted < target and _quota_allows(store, provider):
            try:
                raw = _call_provider(provider,
                                     f"Focus area: {domains_hint}. "
                                     "Generate one new task.")
            except (QuotaExceeded, requests.RequestException) as e:
                log.warning("provider %s: %s", provider["name"], e)
                break
            t = _parse_task(raw)
            if not t:
                continue
            task = {
                "domain": t.get("domain", "rust_code"),
                "difficulty": int(t.get("difficulty", 2)),
                "provenance": "llm_api",
                "prompt": t["prompt"],
                "verifier": {
                    "kind": "cargo_test",
                    "tests": t["tests"],
                    "reference": t["reference_solution"],
                    "timeout_s": cfg["verification"]["cargo_test_timeout_s"],
                },
            }
            # Verifier-first admission: tests must pass on the reference.
            res = verifier.verify_admission(task, cfg, workdir)
            if not res.passed:
                log.info("rejected generated task (verifier failed): %s",
                         res.detail.get("error", res.detail.get("output_tail", "")[-200:]))
                store.set_state("gen_rejected",
                                int(store.get_state("gen_rejected", "0")) + 1)
                continue
            store.add_task(task)
            _bump(store, provider)
            admitted += 1
    return admitted