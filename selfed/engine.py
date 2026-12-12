"""Inference engine: thin client for a llama-server (OpenAI-compatible API).

One server process = one resident model. The orchestrator is responsible for
restarting llama-server with a different GGUF/LoRA when swapping candidates.
"""
from __future__ import annotations

import time

import requests


class EngineError(RuntimeError):
    pass


class Engine:
    def __init__(self, url: str, api_key: str = "", context: int = 8192,
                 timeout: int = 600):
        self.url = url.rstrip("/")
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.context = context
        self.timeout = timeout

    def healthy(self) -> bool:
        try:
            r = requests.get(f"{self.url}/health", timeout=5)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def chat(self, messages: list[dict], temperature: float = 0.7,
             max_tokens: int = 2048, response_format: dict | None = None) -> dict:
        """Return {text, prompt_tokens, completion_tokens, latency_s, tok_s}."""
        payload: dict = {
            "messages": messages,
            "temperature": temperature,
            "n_predict": max_tokens,
            "stream": False,
            "cache_prompt": True,
        }
        if response_format:
            payload["response_format"] = response_format
        t0 = time.time()
        try:
            r = requests.post(f"{self.url}/v1/chat/completions",
                              json=payload, headers=self.headers,
                              timeout=self.timeout)
        except requests.RequestException as e:
            raise EngineError(f"llama-server unreachable: {e}") from e
        if r.status_code != 200:
            raise EngineError(f"llama-server {r.status_code}: {r.text[:500]}")
        data = r.json()
        latency = time.time() - t0
        usage = data.get("usage", {})
        comp_tok = usage.get("completion_tokens") or 0
        return {
            "text": data["choices"][0]["message"]["content"],
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": comp_tok,
            "latency_s": latency,
            "tok_s": comp_tok / latency if latency > 0 and comp_tok else 0.0,
        }

    def benchmark_decode(self, prompt_tokens: int, decode_tokens: int,
                         prompt: str | None = None) -> dict:
        """Fixed-work benchmark for the speed gate. Returns tok/s + VRAM if reported."""
        text = prompt or ("Explain in detail how ownership and borrowing work in "
                          "Rust, with examples. " * 60)[: prompt_tokens * 4]
        t0 = time.time()
        out = self.chat([{"role": "user", "content": text}],
                        temperature=0.0, max_tokens=decode_tokens)
        elapsed = time.time() - t0
        return {
            "prompt_tok_s": out["prompt_tokens"] / elapsed if elapsed else 0.0,
            "decode_tok_s": out["completion_tokens"] / out["latency_s"]
            if out["latency_s"] else 0.0,
            "elapsed_s": elapsed,
        }