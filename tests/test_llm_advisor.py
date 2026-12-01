"""AI coach: key handling, anonymised payloads, JSON parsing and fallback (no network)."""
import json

import pytest

from attention_pipeline.llm_advisor import LLMAdvisor, _parse_json, lesson_digest


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def test_unavailable_without_key():
    st = LLMAdvisor().status()
    assert st["available"] is False and "API key" in st["reason"]
    with pytest.raises(RuntimeError):
        LLMAdvisor().advise({"t": 1}, {})


def test_provider_choice(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
    assert LLMAdvisor().backend()[0] == "openai"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic")
    assert LLMAdvisor().backend()[0] == "anthropic"          # Claude preferred when both are set
    assert LLMAdvisor(provider="openai").backend()[0] == "openai"
    assert LLMAdvisor(enabled=False).backend()[0] is None


def test_config_loads():
    adv = LLMAdvisor.from_config()
    assert adv.provider in ("auto", "anthropic", "openai") and adv.timeout > 0


def test_parse_json_tolerates_wrapping():
    assert _parse_json('Sure:\n```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(ValueError):
        _parse_json("no json here")


def test_advise_sends_only_anonymised_numbers(monkeypatch):
    sent = {}

    def fake_call(self, system, user):
        sent["user"] = user
        return {"explanation": "x", "teaching_recommendation": "y", "intervention_suggestion": "wait and watch",
                "confidence": "low", "source": "test:model"}

    monkeypatch.setattr(LLMAdvisor, "_call", fake_call)
    adv = LLMAdvisor()
    out = adv.advise({"t": 4.6, "student": 26, "kind": "sudden", "score": 30, "cue": "using phone",
                      "video": "secret_name.mp4"}, {"students_tracked": 22, "class_mean_score": 54})
    body = json.loads(sent["user"])
    assert "secret_name" not in sent["user"] and "video" not in body["alert"]
    assert body["alert"]["behaviour_cue"] == "using phone"
    assert out["teaching_recommendation"] == "y" and out["source"] == "test:model"
    # cached: same alert does not call again
    sent.clear()
    adv.advise({"t": 4.6, "student": 26, "kind": "sudden", "score": 30, "cue": "using phone"},
               {"students_tracked": 22, "class_mean_score": 54})
    assert not sent


def test_lesson_digest_has_no_identifiers():
    payload = {"title": "Rajon lab", "video": "uploads/x.mp4", "duration": 30.0, "students_tracked": 16,
               "class_mean": 51.2, "low_share": 22.0, "timeline": [[0.5, 50, 20, 16], [1.0, 48, 25, 16]],
               "alerts": [{"t": 4.6, "student": 3, "kind": "sudden", "cue": "looking left", "score": 30}],
               "students": [{"cue": "looking left"}, {"cue": "reading"}]}
    d = json.dumps(lesson_digest(payload))
    assert "Rajon" not in d and "uploads" not in d and "x.mp4" not in d


def _lesson(n_alerts=3):
    return {"duration": 30.0, "students_tracked": 16, "class_mean": 51.0, "low_share": 22.0,
            "timeline": [[1.0, 50, 20, 16], [2.0, 48, 25, 16]],
            "alerts": [{"t": 4.0 + i, "student": i + 1, "kind": "sudden", "score": 30, "cue": "looking left",
                        "recommendation": "rule advice"} for i in range(n_alerts)],
            "students": [{"cue": "looking left"}]}


def test_enrich_without_key_keeps_rule_advice():
    from attention_pipeline.llm_advisor import enrich_payload
    p = _lesson()
    r = enrich_payload(p, LLMAdvisor())
    assert r["used"] is False and p["ai_status"]["used"] is False
    assert all("ai" not in a and a["recommendation"] == "rule advice" for a in p["alerts"])


def test_enrich_adds_advice_summary_and_respects_cap(monkeypatch):
    from attention_pipeline.llm_advisor import enrich_payload
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")

    def fake_call(self, system, user):
        if "moments" in system:
            return {"summary": "steady", "moments": [], "suggestions": ["a", "b", "c"], "caveat": "c", "source": "t:m"}
        return {"explanation": "e", "teaching_recommendation": "r", "intervention_suggestion": "wait and watch",
                "confidence": "low", "source": "t:m"}

    monkeypatch.setattr(LLMAdvisor, "_call", fake_call)
    p = _lesson(5)
    r = enrich_payload(p, LLMAdvisor(), max_alerts=3)
    assert r["advised"] == 3 and r["failed"] == 0 and r["summary"]
    assert [("ai" in a) for a in p["alerts"]] == [True, True, True, False, False]
    assert p["alerts"][0]["recommendation"] == "rule advice"          # rule advice kept
    assert p["ai_summary"]["suggestions"] == ["a", "b", "c"]
    assert p["ai_status"]["used"] and p["ai_status"]["advised_alerts"] == 3


def test_enrich_survives_failing_calls(monkeypatch):
    from attention_pipeline.llm_advisor import enrich_payload
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")

    def flaky(self, system, user):
        if "moments" in system:
            raise TimeoutError("slow")
        return {"explanation": "e", "teaching_recommendation": "r", "intervention_suggestion": "x", "source": "t:m"}

    monkeypatch.setattr(LLMAdvisor, "_call", flaky)
    p = _lesson(2)
    r = enrich_payload(p, LLMAdvisor())
    assert r["advised"] == 2 and r["failed"] == 1 and "ai_summary" not in p
