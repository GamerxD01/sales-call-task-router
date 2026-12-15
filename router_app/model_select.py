"""Automatic model selection.

Instead of hard-coding model names (which get renamed and retired every few months),
each provider's live model list is fetched once and ranked by simple rules:
newer generation > older, the right size/tier for fast structured extraction,
and no embedding / speech / safety / vision-only models.

Set GEMINI_MODEL / GROQ_MODEL / NVIDIA_MODEL in .env to pin a model instead.
"""
from __future__ import annotations

import re
import time

import requests

# Used only when the provider's model list can't be fetched.
FALLBACK = {
    "gemini": ["gemini-flash-latest", "gemini-2.5-flash"],
    "groq": ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"],
    "nvidia": ["nvidia/llama-3.3-nemotron-super-49b-v1.5", "nvidia/llama-3.3-nemotron-super-49b-v1"],
}

_CACHE: dict[str, tuple[float, list[str]]] = {}
CACHE_TTL = 6 * 3600


def _num(pattern: str, text: str, default: float = 0.0) -> float:
    m = re.search(pattern, text)
    try:
        return float(m.group(1)) if m else default
    except ValueError:
        return default


# ------------------------------------------------------------------ ranking rules

GEMINI_EXCLUDE = re.compile(r"embed|aqa|imagen|image|tts|audio|live|veo|learnlm|robotics|computer-use|native|gemma|thinking-exp")


def rank_gemini(names: list[str]) -> list[str]:
    scored = []
    for n in names:
        n = n.removeprefix("models/")
        if not n.startswith("gemini") or GEMINI_EXCLUDE.search(n):
            continue
        if n.endswith("-latest"):
            version = 99.0  # auto-updating alias: always the newest of its tier
        else:
            version = _num(r"gemini-(\d+(?:\.\d+)?)", n)
            if not version:
                continue
        # flash: best speed/quality for JSON extraction; pro: smarter but slower, tighter free quota
        tier = 3 if "flash" in n and "lite" not in n else 2 if "pro" in n else 1 if "lite" in n else 0
        unstable = 1 if re.search(r"preview|exp", n) else 0
        dated = 1 if re.search(r"-\d{2}-\d{4}|-\d{3}$", n) else 0  # pinned snapshots rank below the main alias
        scored.append((version, tier, -unstable, -dated, n))
    return [s[-1] for s in sorted(scored, reverse=True)]


OPENAI_EXCLUDE = re.compile(r"whisper|tts|guard|safety|embed|rerank|playai|distil|vision|-vl|ocr|parse|retriever|reward|audio|speech|compound|orpheus")


def _size_b(name: str) -> float:
    """Parameter count in billions from names like '120b', '49b', '8x7b'."""
    m = re.search(r"(\d+)x(\d+)b", name)
    if m:
        return float(m.group(1)) * float(m.group(2))
    return _num(r"(\d+(?:\.\d+)?)b(?![a-z])", name, default=30.0)


def rank_groq(ids: list[str]) -> list[str]:
    scored = []
    for i in ids:
        low = i.lower()
        if OPENAI_EXCLUDE.search(low):
            continue
        size = min(_size_b(low), 200)  # bigger is better for extraction quality; Groq keeps it fast
        scored.append((size, i))
    return [s[-1] for s in sorted(scored, reverse=True)]


NVIDIA_EXCLUDE = re.compile(r"safety|guard|reward|embed|rerank|retriever|parse|-vl|vlm|omni|ocr|audio|asr|tts|mini|content")


def rank_nvidia(ids: list[str]) -> list[str]:
    scored = []
    for i in ids:
        low = i.lower()
        if "nemotron" not in low or NVIDIA_EXCLUDE.search(low):
            continue
        generation = _num(r"nemotron-(\d+(?:\.\d+)?)-", low, default=1.0)
        # super: strong and still quick; ultra: strongest but slow; nano: fast but weaker
        tier = 3 if "super" in low else 2 if "ultra" in low else 0 if "nano" in low else 1
        revision = _num(r"-v(\d+(?:\.\d+)?)$", low)
        scored.append((generation, tier, revision, i))
    return [s[-1] for s in sorted(scored, reverse=True)]


RANKERS = {"gemini": rank_gemini, "groq": rank_groq, "nvidia": rank_nvidia}


# ------------------------------------------------------------------ discovery

def list_models(provider: str, key: str, base_url: str | None, timeout: int = 15) -> list[str]:
    if provider == "gemini":
        r = requests.get("https://generativelanguage.googleapis.com/v1beta/models",
                         params={"pageSize": 1000}, headers={"x-goog-api-key": key}, timeout=timeout)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])
                if "generateContent" in m.get("supportedGenerationMethods", [])]
    r = requests.get(f"{base_url}/models", headers={"Authorization": f"Bearer {key}"}, timeout=timeout)
    r.raise_for_status()
    return [m["id"] for m in r.json().get("data", [])]


def candidates(provider: str, key: str, base_url: str | None) -> tuple[list[str], str]:
    """Ranked model ids for a provider and where they came from ('live' or 'fallback')."""
    hit = _CACHE.get(provider)
    if hit and time.time() - hit[0] < CACHE_TTL:
        return hit[1], "live" if hit[1] is not FALLBACK[provider] else "fallback"
    try:
        ranked = RANKERS[provider](list_models(provider, key, base_url))
        if ranked:
            _CACHE[provider] = (time.time(), ranked)
            return ranked, "live"
    except Exception:
        pass
    # Remember the fallback for 5 minutes so a provider outage doesn't slow every request.
    _CACHE[provider] = (time.time() - CACHE_TTL + 300, FALLBACK[provider])
    return FALLBACK[provider], "fallback"
