from unittest import mock

from router_app import llm as llm_mod
from router_app.llm import LLMClient
from router_app.model_select import rank_gemini, rank_groq, rank_nvidia


def test_gemini_prefers_newest_stable_flash():
    names = ["models/gemini-2.0-flash", "models/gemini-2.5-flash", "models/gemini-2.5-pro",
             "models/gemini-3.5-flash-preview", "models/gemini-3.5-flash", "models/gemini-3.5-flash-lite",
             "models/text-embedding-004", "models/gemini-2.5-flash-preview-tts", "models/gemma-3-27b-it"]
    ranked = rank_gemini(names)
    assert ranked[0] == "gemini-3.5-flash"
    assert not any("embedding" in r or "tts" in r or "gemma" in r for r in ranked)


def test_gemini_latest_alias_wins():
    assert rank_gemini(["models/gemini-2.5-flash", "models/gemini-flash-latest"])[0] == "gemini-flash-latest"


def test_groq_prefers_bigger_chat_models_and_skips_speech():
    ids = ["whisper-large-v3", "llama-3.1-8b-instant", "llama-3.3-70b-versatile",
           "openai/gpt-oss-120b", "meta-llama/llama-guard-4-12b", "playai-tts"]
    assert rank_groq(ids) == ["openai/gpt-oss-120b", "llama-3.3-70b-versatile", "llama-3.1-8b-instant"]


def test_nvidia_prefers_newest_nemotron_super():
    ids = ["meta/llama-3.1-405b-instruct", "nvidia/llama-3.3-nemotron-super-49b-v1",
           "nvidia/llama-3.3-nemotron-super-49b-v1.5", "nvidia/nemotron-3-super-120b-a12b",
           "nvidia/nemotron-3-ultra-550b-a55b", "nvidia/llama-3.1-nemotron-safety-guard-8b-v3",
           "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"]
    ranked = rank_nvidia(ids)
    assert ranked[:2] == ["nvidia/nemotron-3-super-120b-a12b", "nvidia/nemotron-3-ultra-550b-a55b"]
    assert "nvidia/llama-3.3-nemotron-super-49b-v1.5" in ranked
    assert not any("safety" in r or "omni" in r or r.startswith("meta/") for r in ranked)


class Resp:
    def __init__(self, status, payload=None, text=""):
        self.status_code, self._p, self.text = status, payload, text or str(payload)

    def json(self):
        return self._p


def test_retired_model_falls_through_to_next_ranked_model(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setenv("GROQ_MODEL", "auto")
    client = LLMClient(providers=["groq"], max_retries=0)
    tried = []

    def fake_post(url, json, headers, timeout):
        tried.append(json["model"])
        if json["model"] == "big-120b":
            return Resp(404, text='{"error":"The model big-120b has been decommissioned"}')
        return Resp(200, {"choices": [{"message": {"content": '{"ok": true}'}}]})

    with mock.patch.object(llm_mod, "candidates", return_value=(["big-120b", "mid-70b"], "live")), \
         mock.patch.object(llm_mod.requests, "post", side_effect=fake_post):
        r = client.complete("s", "u")
    assert tried == ["big-120b", "mid-70b"] and r.model == "mid-70b"


def test_pinned_model_skips_discovery(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-pinned")
    with mock.patch.object(llm_mod, "candidates") as cand:
        assert LLMClient(providers=["gemini"]).models_for("gemini") == ["gemini-pinned"]
        cand.assert_not_called()


def test_falls_back_to_next_provider_on_auth_error(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "bad")
    monkeypatch.setenv("GROQ_API_KEY", "x")
    for v in ("GEMINI_MODEL", "GROQ_MODEL"):
        monkeypatch.setenv(v, "auto")

    def fake_post(url, json, headers, timeout):
        if "googleapis" in url:
            return Resp(401, text="API key not valid")
        return Resp(200, {"choices": [{"message": {"content": "{}"}}]})

    with mock.patch.object(llm_mod, "candidates", return_value=(["m1"], "live")), \
         mock.patch.object(llm_mod.requests, "post", side_effect=fake_post):
        r = LLMClient(providers=["gemini", "groq"], max_retries=0).complete("s", "u")
    assert r.provider == "groq"


def test_streamlit_secrets_take_priority_over_env(monkeypatch):
    import sys
    import types

    from router_app.config import get_setting

    fake = types.ModuleType("streamlit")
    fake.secrets = {"GROQ_API_KEY": "from-secrets"}
    monkeypatch.setitem(sys.modules, "streamlit", fake)
    monkeypatch.setenv("GROQ_API_KEY", "from-env")
    monkeypatch.setenv("NVIDIA_API_KEY", "env-only")
    assert get_setting("GROQ_API_KEY") == "from-secrets"
    assert get_setting("NVIDIA_API_KEY") == "env-only"
    assert get_setting("MISSING", "d") == "d"
