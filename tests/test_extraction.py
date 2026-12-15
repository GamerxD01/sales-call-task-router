import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from router_app.extractor import (call_id_for, extract, fixture_for, normalize_transcript,
                                  parse_extraction, parse_json_block)
from router_app.models import Role
from router_app.router import evidence_in_transcript

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "data" / "fixtures"
TR = ROOT / "data" / "transcripts"


def minimal(**over):
    d = {
        "account_name": "Acme", "industry": "SaaS", "region": "NA", "deal_stage": "Demo",
        "summary": "s",
        "action_items": [{
            "description": "Send the SOC 2 report", "required_role": "InfoSec",
            "role_confidence": 0.9, "evidence_quote": "send the SOC 2 report",
        }],
    }
    d.update(over)
    return d


@pytest.mark.parametrize("name", ["01_finvault_discovery", "02_medaxis_proposal", "03_kraftwerk_negotiation"])
def test_fixtures_are_valid(name):
    ext = parse_extraction((FIX / f"{name}.json").read_text(encoding="utf-8"))
    assert ext.action_items


@pytest.mark.parametrize("name", ["01_finvault_discovery", "02_medaxis_proposal", "03_kraftwerk_negotiation"])
def test_fixture_evidence_is_really_in_transcript(name):
    ext = parse_extraction((FIX / f"{name}.json").read_text(encoding="utf-8"))
    transcript = (TR / f"{name}.txt").read_text(encoding="utf-8")
    for item in ext.action_items:
        assert evidence_in_transcript(item.evidence_quote, transcript), item.evidence_quote


def test_parses_json_wrapped_in_fences_and_think_tags():
    raw = "<think>let me reason</think>\nSure! Here it is:\n```json\n" + json.dumps(minimal()) + "\n```\nHope that helps."
    ext = parse_extraction(raw)
    assert ext.account_name == "Acme"


def test_role_aliases_are_coerced():
    d = minimal()
    d["action_items"][0]["required_role"] = "Solutions Engineer"
    assert parse_extraction(json.dumps(d)).action_items[0].required_role is Role.SE


def test_region_and_stage_are_normalized():
    ext = parse_extraction(json.dumps(minimal(region="India", deal_stage="negotiation")))
    assert ext.region == "APAC"
    assert ext.deal_stage.value == "Negotiation"


def test_skills_lowercased_and_confidence_clamped():
    d = minimal()
    d["action_items"][0]["skills"] = ["SOC 2", "  Pen Test "]
    d["action_items"][0]["role_confidence"] = 1.7
    item = parse_extraction(json.dumps(d)).action_items[0]
    assert item.skills == ["soc 2", "pen test"]
    assert item.role_confidence == 1.0


def test_missing_required_field_fails():
    d = minimal()
    del d["action_items"][0]["evidence_quote"]
    with pytest.raises(ValidationError):
        parse_extraction(json.dumps(d))


def test_unknown_role_fails():
    d = minimal()
    d["action_items"][0]["required_role"] = "Janitor"
    with pytest.raises(ValidationError):
        parse_extraction(json.dumps(d))


def test_no_action_items_fails():
    with pytest.raises(ValidationError):
        parse_extraction(json.dumps(minimal(action_items=[])))


def test_garbage_output_fails():
    with pytest.raises(ValueError):
        parse_json_block("I could not find anything.")


def test_call_id_ignores_windows_line_endings():
    t = "A: hello\nB: hi\n"
    assert call_id_for(t) == call_id_for(t.replace("\n", "\r\n"))
    assert normalize_transcript("x \r\ny") == "x\ny"


def test_offline_finds_fixture_and_rejects_unknown_transcript():
    t = (TR / "02_medaxis_proposal.txt").read_text(encoding="utf-8")
    assert fixture_for(t.replace("\n", "\r\n")) is not None
    ext, meta = extract(t, client=None, offline=True)
    assert ext.account_name == "MedAxis Health" and meta.provider == "offline-fixture"
    with pytest.raises(Exception):
        extract("random new call", client=None, offline=True)


class FakeClient:
    """Returns bad JSON first, valid JSON on the repair attempt."""
    available = True

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0

    def complete(self, system, user, json_mode=True, temperature=0.0):
        from router_app.llm import LLMResponse
        self.calls += 1
        return LLMResponse(text=self.outputs.pop(0), provider="fake", model="fake-1")


def test_repair_pass_fixes_invalid_output():
    bad = json.dumps(minimal(deal_stage="Somewhere"))
    good = json.dumps(minimal())
    client = FakeClient([bad, good])
    ext, meta = extract("call text", client)
    assert meta.repaired and client.calls == 2 and ext.deal_stage.value == "Demo"
