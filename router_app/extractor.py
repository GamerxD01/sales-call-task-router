"""Transcript -> validated CallExtraction.

Flow: LLM (JSON mode) -> robust JSON parse -> Pydantic validation.
If validation fails, the error is sent back to the model once ("repair" pass).
If no API key is configured, offline mode returns a saved fixture for the bundled samples.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from . import prompts
from .llm import LLMClient, LLMError
from .models import CallExtraction

ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPTS = ROOT / "data" / "transcripts"
FIXTURES = ROOT / "data" / "fixtures"


class ExtractionError(RuntimeError):
    pass


@dataclass
class ExtractionMeta:
    provider: str
    model: str
    repaired: bool = False
    notes: list = field(default_factory=list)


def normalize_transcript(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in text.strip().split("\n"))


def call_id_for(text: str) -> str:
    """Same transcript -> same id. Used for idempotent re-processing."""
    return hashlib.sha256(normalize_transcript(text).encode("utf-8")).hexdigest()[:16]


def parse_json_block(raw: str) -> dict:
    """Pull one JSON object out of messy model output: code fences, <think> blocks,
    leading chatter, trailing text."""
    if raw is None:
        raise ValueError("empty model output")
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in model output")
    return json.loads(text[start:end + 1])


def parse_extraction(raw: str) -> CallExtraction:
    """Raises ValueError (bad JSON) or ValidationError (wrong shape)."""
    return CallExtraction.model_validate(parse_json_block(raw))


def fixture_for(transcript: str) -> Path | None:
    cid = call_id_for(transcript)
    for t in sorted(TRANSCRIPTS.glob("*.txt")):
        if call_id_for(t.read_text(encoding="utf-8")) == cid:
            f = FIXTURES / f"{t.stem}.json"
            return f if f.exists() else None
    return None


def extract(transcript: str, client: LLMClient | None, offline: bool = False) -> tuple[CallExtraction, ExtractionMeta]:
    transcript = normalize_transcript(transcript)

    if offline or client is None or not client.available:
        fx = fixture_for(transcript)
        if not fx:
            raise ExtractionError(
                "Offline mode only works for the bundled sample transcripts. "
                "Add GEMINI_API_KEY / GROQ_API_KEY / NVIDIA_API_KEY to .env to process new calls."
            )
        return parse_extraction(fx.read_text(encoding="utf-8")), ExtractionMeta("offline-fixture", fx.name)

    try:
        resp = client.complete(prompts.EXTRACTION_SYSTEM, prompts.extraction_user_prompt(transcript))
    except LLMError as e:
        raise ExtractionError(str(e)) from e
    meta = ExtractionMeta(resp.provider, resp.model, notes=list(resp.attempts))
    try:
        return parse_extraction(resp.text), meta
    except (ValueError, ValidationError) as first_err:
        meta.notes.append(f"validation failed, repairing: {str(first_err)[:200]}")
        try:
            resp2 = client.complete(prompts.EXTRACTION_SYSTEM,
                                    prompts.repair_prompt(transcript, resp.text, str(first_err)))
            meta.provider, meta.model, meta.repaired = resp2.provider, resp2.model, True
            return parse_extraction(resp2.text), meta
        except (ValueError, ValidationError, LLMError) as second_err:
            raise ExtractionError(f"Model output failed validation twice: {second_err}") from second_err
