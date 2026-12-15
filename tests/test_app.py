"""Smoke tests for the Streamlit app using Streamlit's AppTest runner."""
import json
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

from router_app import llm as llm_mod

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")


import pytest


@pytest.fixture(autouse=True)
def no_real_keys(monkeypatch):
    """Keep tests hermetic: ignore any real .env file and keys on this machine."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    for k in ("GEMINI_API_KEY", "GROQ_API_KEY", "NVIDIA_API_KEY", "LLM_PROVIDERS",
              "MAX_LIVE_RUNS_PER_SESSION", "MAX_TRANSCRIPT_CHARS"):
        monkeypatch.delenv(k, raising=False)


def _btn(at, label):
    return next(b for b in at.button if b.label == label)


def test_offline_process_all_fills_board_and_review_queue():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    _btn(at, "Process all 3 sample calls").click().run()
    assert not at.exception
    store = at.session_state["store"]
    assert len(store.deals()) == 3
    assert len(store.tasks(status="needs_review")) == 4
    assert any("Done" in s.value for s in at.success)


class Resp:
    def __init__(self, payload):
        self.status_code, self._p, self.text = 200, payload, ""

    def json(self):
        return self._p


def test_live_runs_are_capped_per_session(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("LLM_PROVIDERS", "groq")
    monkeypatch.setenv("MAX_LIVE_RUNS_PER_SESSION", "2")
    fixture = (ROOT / "data" / "fixtures" / "02_medaxis_proposal.json").read_text(encoding="utf-8")
    calls = []

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append(json["model"])
        content = fixture if json.get("response_format") else "Subject: Hi\n\nThanks!"
        return Resp({"choices": [{"message": {"content": content}}]})

    with mock.patch.object(llm_mod, "candidates", return_value=(["fake-model"], "live")), \
         mock.patch.object(llm_mod.requests, "post", side_effect=fake_post):
        at = AppTest.from_file(APP, default_timeout=60).run()
        at.selectbox[0].select("(paste your own)").run()
        at.text_area[0].input("Rep: we will send the BAA this week.").run()
        for _ in range(2):
            _btn(at, "Extract and route").click().run()
            assert not at.error
        assert at.session_state["live_runs"] == 2
        _btn(at, "Extract and route").click().run()  # third run: over the cap
        assert at.error and "live LLM runs" in at.error[0].value
        assert at.session_state["live_runs"] == 2
    assert len([c for c in calls]) == 4  # 2 extractions + 2 emails, nothing after the cap


def test_transcript_length_limit_is_enforced():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert at.text_area[0].max_chars == 15000
