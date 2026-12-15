"""Small LLM client with provider fallback.

Order comes from LLM_PROVIDERS (default: gemini,groq,nvidia). Each provider is
tried with retries and exponential backoff on 429/5xx/timeouts; if it still fails,
the next provider is used. Plain REST via `requests`, so no SDK version drift.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import requests

PROVIDERS = {
    "gemini": {
        "key_env": "GEMINI_API_KEY",
        "model_env": "GEMINI_MODEL",
        "default_model": "gemini-3.5-flash",
    },
    "groq": {
        "key_env": "GROQ_API_KEY",
        "model_env": "GROQ_MODEL",
        "default_model": "llama-3.3-70b-versatile",
        "base_url": "https://api.groq.com/openai/v1",
        "json_mode": True,
    },
    "nvidia": {
        "key_env": "NVIDIA_API_KEY",
        "model_env": "NVIDIA_MODEL",
        "default_model": "nvidia/llama-3.3-nemotron-super-49b-v1.5",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "json_mode": False,
    },
}

RETRYABLE = {408, 409, 425, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    attempts: list = field(default_factory=list)  # log of failures before success


class LLMClient:
    def __init__(self, providers: list[str] | None = None, timeout: int = 60, max_retries: int = 2):
        order = providers or [p.strip() for p in os.getenv("LLM_PROVIDERS", "gemini,groq,nvidia").split(",") if p.strip()]
        self.providers = [p for p in order if p in PROVIDERS and os.getenv(PROVIDERS[p]["key_env"])]
        self.timeout = timeout
        self.max_retries = max_retries

    @property
    def available(self) -> bool:
        return bool(self.providers)

    def describe(self) -> str:
        if not self.providers:
            return "offline (no API keys found)"
        return " -> ".join(f"{p}:{self._model(p)}" for p in self.providers)

    @staticmethod
    def _model(p: str) -> str:
        cfg = PROVIDERS[p]
        return os.getenv(cfg["model_env"]) or cfg["default_model"]

    def complete(self, system: str, user: str, json_mode: bool = True, temperature: float = 0.0) -> LLMResponse:
        if not self.providers:
            raise LLMError("No LLM provider configured. Add a key to .env or use offline mode.")
        failures = []
        for p in self.providers:
            for attempt in range(self.max_retries + 1):
                try:
                    text = self._call(p, system, user, json_mode, temperature)
                    return LLMResponse(text=text, provider=p, model=self._model(p), attempts=failures)
                except _Retryable as e:
                    failures.append(f"{p} attempt {attempt + 1}: {e}")
                    if attempt < self.max_retries:
                        time.sleep(min(8, 1.5 * 2 ** attempt))
                except Exception as e:  # auth errors, bad model name: no point retrying this provider
                    failures.append(f"{p}: {e}")
                    break
        raise LLMError("All providers failed: " + " | ".join(failures))

    # ------------------------------------------------------------ providers

    def _call(self, p: str, system: str, user: str, json_mode: bool, temperature: float) -> str:
        cfg = PROVIDERS[p]
        key = os.environ[cfg["key_env"]]
        model = self._model(p)
        try:
            if p == "gemini":
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                body = {
                    "systemInstruction": {"parts": [{"text": system}]},
                    "contents": [{"role": "user", "parts": [{"text": user}]}],
                    "generationConfig": {"temperature": temperature},
                }
                if json_mode:
                    body["generationConfig"]["responseMimeType"] = "application/json"
                r = requests.post(url, json=body, headers={"x-goog-api-key": key}, timeout=self.timeout)
                self._raise(r)
                data = r.json()
                parts = data["candidates"][0]["content"]["parts"]
                return "".join(part.get("text", "") for part in parts)

            # OpenAI-compatible (Groq, NVIDIA NIM)
            body = {
                "model": model,
                "temperature": temperature,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "max_tokens": 4096,
            }
            if json_mode and cfg.get("json_mode"):
                body["response_format"] = {"type": "json_object"}
            r = requests.post(f"{cfg['base_url']}/chat/completions", json=body,
                              headers={"Authorization": f"Bearer {key}"}, timeout=self.timeout)
            self._raise(r)
            return r.json()["choices"][0]["message"]["content"] or ""
        except requests.Timeout as e:
            raise _Retryable(f"timeout: {e}") from e
        except requests.ConnectionError as e:
            raise _Retryable(f"connection: {e}") from e

    @staticmethod
    def _raise(r: requests.Response):
        if r.status_code in RETRYABLE:
            raise _Retryable(f"HTTP {r.status_code}: {r.text[:200]}")
        if r.status_code >= 400:
            raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")


class _Retryable(Exception):
    pass
