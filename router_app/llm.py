"""Small LLM client with provider fallback.

Order comes from LLM_PROVIDERS (default: gemini,groq,nvidia). Models are picked
automatically from each provider's live model list (see model_select.py). For each
provider the top-ranked models are tried in turn: 429/5xx/timeouts are retried with
exponential backoff, a retired or unsupported model moves on to the next model, and
auth or quota failures move on to the next provider. Plain REST via `requests`, so no SDK version drift.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import requests

from .config import get_setting
from .model_select import candidates

PROVIDERS = {
    "gemini": {
        "key_env": "GEMINI_API_KEY",
        "model_env": "GEMINI_MODEL",
    },
    "groq": {
        "key_env": "GROQ_API_KEY",
        "model_env": "GROQ_MODEL",
        "base_url": "https://api.groq.com/openai/v1",
        "json_mode": True,
    },
    "nvidia": {
        "key_env": "NVIDIA_API_KEY",
        "model_env": "NVIDIA_MODEL",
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


class _ModelError(Exception):
    """This model is unusable (retired, renamed, unsupported option): try the next one."""


MODELS_PER_PROVIDER = 3  # how many ranked models to try before moving to the next provider


class LLMClient:
    def __init__(self, providers: list[str] | None = None, timeout: int = 60, max_retries: int = 2):
        order = providers or [p.strip() for p in get_setting("LLM_PROVIDERS", "gemini,groq,nvidia").split(",") if p.strip()]
        self.providers = [p for p in order if p in PROVIDERS and get_setting(PROVIDERS[p]["key_env"])]
        self.timeout = timeout
        self.max_retries = max_retries

    @property
    def available(self) -> bool:
        return bool(self.providers)

    def describe(self) -> str:
        if not self.providers:
            return "offline (no API keys found)"
        return " -> ".join(f"{p}:{self.models_for(p)[0]}" for p in self.providers)

    def models_for(self, p: str) -> list[str]:
        """Pinned model from .env if set, otherwise the best models the provider offers right now."""
        cfg = PROVIDERS[p]
        pinned = (get_setting(cfg["model_env"]) or "").strip()
        if pinned and pinned.lower() != "auto":
            return [pinned]
        ranked, _ = candidates(p, get_setting(cfg["key_env"]), cfg.get("base_url"))
        return ranked[:MODELS_PER_PROVIDER]

    def complete(self, system: str, user: str, json_mode: bool = True, temperature: float = 0.0) -> LLMResponse:
        if not self.providers:
            raise LLMError("No LLM provider configured. Add a key to .env or use offline mode.")
        failures = []
        for p in self.providers:
            for model in self.models_for(p):
                try:
                    text = self._call_with_retry(p, model, system, user, json_mode, temperature, failures)
                    return LLMResponse(text=text, provider=p, model=model, attempts=failures)
                except _ModelError as e:  # retired / unsupported model: try the next ranked one
                    failures.append(f"{p}:{model}: {e}")
                    continue
                except Exception as e:  # auth error, quota exhausted after retries: next provider
                    failures.append(f"{p}:{model}: {e}")
                    break
        raise LLMError("All providers failed: " + " | ".join(failures))

    def _call_with_retry(self, p, model, system, user, json_mode, temperature, failures) -> str:
        for attempt in range(self.max_retries + 1):
            try:
                return self._call(p, model, system, user, json_mode, temperature)
            except _Retryable as e:
                failures.append(f"{p}:{model} attempt {attempt + 1}: {e}")
                if attempt == self.max_retries:
                    raise LLMError(f"still failing after {attempt + 1} attempts") from e
                time.sleep(min(8, 1.5 * 2 ** attempt))

    # ------------------------------------------------------------ providers

    def _call(self, p: str, model: str, system: str, user: str, json_mode: bool, temperature: float) -> str:
        cfg = PROVIDERS[p]
        key = get_setting(cfg["key_env"])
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
        if r.status_code in (400, 404, 422) and re.search(r"model|not found|not supported|decommission|deprecat|response_format|json", r.text, re.I):
            raise _ModelError(f"HTTP {r.status_code}: {r.text[:200]}")
        if r.status_code >= 400:
            raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")


class _Retryable(Exception):
    pass
