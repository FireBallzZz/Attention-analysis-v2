"""LLM teaching coach for the dashboard (optional; rule-based advice stays the default).

Privacy: only an anonymised, structured description of an alert or a lesson is sent
(track number, time, score, drop kind, behaviour cue, class statistics). No images,
video, names or faces ever leave the computer.

Keys are read from the environment only and are never written to any file:
    ANTHROPIC_API_KEY  -> Claude (preferred when both are set)
    OPENAI_API_KEY     -> OpenAI
Settings (provider, models, timeout) live in configs/pipeline.yaml under `llm:`.
"""
from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]

COACH_SYSTEM = """You are an experienced instructional coach sitting beside a university teacher in Bangladesh.
A classroom-attention system has flagged a moment. Its attention score is RELATIVE to the class and is
only moderately reliable (about 55% balanced accuracy in a new room), so treat it as a hint, not a fact.
Give practical, kind, in-the-moment advice. Never shame or single out the student publicly; prefer
whole-class moves or a quiet private check. Do not invent names, grades, diagnoses or medical claims.
Reply with ONLY a JSON object with these keys:
  "explanation": one sentence on what the signals may mean, including one plausible innocent reason,
  "teaching_recommendation": one concrete action the teacher can take in the next minute,
  "intervention_suggestion": one of "wait and watch", "prompt the whole class", "quiet private check",
                             followed by a short reason,
  "confidence": "low" or "medium" (never "high"; the detector is imperfect).
Keep the whole answer under 110 words."""

SUMMARY_SYSTEM = """You are an experienced instructional coach. You receive anonymised statistics about one
recorded lesson from a classroom-attention system whose scores are relative to the class and only
moderately reliable (about 55% balanced accuracy in a new room). Write a short, supportive summary for
the teacher. Never identify or blame individual students. Reply with ONLY a JSON object:
  "summary": 2 sentences on how attention evolved over the lesson,
  "moments": up to 3 short strings, each "<time> s: <what happened>",
  "suggestions": exactly 3 short, concrete teaching suggestions for the next lesson,
  "caveat": one sentence reminding the teacher that the system measures visible behaviour, not learning.
"groups" splits the room into seat zones (front/middle/back x left/centre/right as seen from the camera).
If one zone clearly lags the others, name it in the summary and aim one suggestion at it.
Keep the whole answer under 170 words."""

GROUP_SYSTEM = """You are an experienced instructional coach. A classroom-attention system reports that one
seat zone (a group of students sitting together) is less attentive than the rest of the class. Scores are
relative to the class and only moderately reliable, so treat them as a hint. Never single out individuals.
Reply with ONLY a JSON object:
  "explanation": one sentence on what may be happening in that part of the room, with one innocent reason
                 (for example a poor view of the board, glare, or distance from the teacher),
  "teaching_recommendation": one concrete move aimed at that zone, like moving closer, asking that side a
                             question, or checking they can see the board,
  "intervention_suggestion": one of "wait and watch", "prompt that group", "change position or seating",
                             followed by a short reason,
  "confidence": "low" or "medium".
Keep the whole answer under 100 words."""


@dataclass
class LLMAdvisor:
    enabled: bool = True
    provider: str = "auto"  # auto | anthropic | openai
    anthropic_model: str = "claude-haiku-5-5"
    openai_model: str = "gpt-4o-mini"
    temperature: float = 0.3
    max_tokens: int = 500
    timeout: float = 30.0
    _cache: dict = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    # ------------------------------------------------------------------ setup
    @classmethod
    def from_config(cls, path: Path | None = None) -> "LLMAdvisor":
        cfg = yaml.safe_load((path or ROOT / "configs" / "pipeline.yaml").read_text(encoding="utf-8")).get("llm", {}) or {}
        return cls(enabled=bool(cfg.get("enabled", True)), provider=str(cfg.get("provider", "auto")),
                   anthropic_model=str(cfg.get("anthropic_model", cls.anthropic_model)),
                   openai_model=str(cfg.get("openai_model", cfg.get("model", cls.openai_model))),
                   temperature=float(cfg.get("temperature", 0.3)), max_tokens=int(cfg.get("max_tokens", 500)),
                   timeout=float(cfg.get("timeout", 30.0)))

    def backend(self) -> tuple[str | None, str | None]:
        """(provider, model) that would be used now, or (None, reason)."""
        if not self.enabled:
            return None, "LLM is disabled in configs/pipeline.yaml (llm.enabled: false)"
        has_a, has_o = bool(os.environ.get("ANTHROPIC_API_KEY")), bool(os.environ.get("OPENAI_API_KEY"))
        if self.provider in ("auto", "anthropic") and has_a:
            return "anthropic", self.anthropic_model
        if self.provider in ("auto", "openai") and has_o:
            return "openai", self.openai_model
        return None, "No API key found. Set ANTHROPIC_API_KEY (Claude) or OPENAI_API_KEY before starting the dashboard."

    def status(self) -> dict:
        prov, model = self.backend()
        return {"available": prov is not None, "provider": prov, "model": model if prov else None,
                "reason": None if prov else model}

    # ------------------------------------------------------------------ calls
    def _call(self, system: str, user: str) -> dict:
        prov, model = self.backend()
        if prov is None:
            raise RuntimeError(model)
        if prov == "anthropic":
            import anthropic

            client = anthropic.Anthropic(timeout=self.timeout)
            msg = client.messages.create(model=model, max_tokens=self.max_tokens,
                                         system=system, messages=[{"role": "user", "content": user}])
            text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        else:
            from openai import OpenAI

            client = OpenAI(timeout=self.timeout)
            resp = client.chat.completions.create(
                model=model, temperature=self.temperature, max_tokens=self.max_tokens,
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            text = resp.choices[0].message.content or ""
        data = _parse_json(text)
        data["source"] = f"{prov}:{model}"
        return data

    def advise(self, alert: dict, context: dict) -> dict:
        """Advice for one alert. `alert`: t, student, kind, score, cue. `context`: lesson-level stats."""
        payload = {
            "alert": {"time_s": alert.get("t"), "student_track": alert.get("student"), "drop_kind": alert.get("kind"),
                      "score_0_100": alert.get("score"), "behaviour_cue": alert.get("cue"),
                      "seat_zone": alert.get("zone")},
            "class": {k: context.get(k) for k in ("students_tracked", "class_mean_score", "share_low_percent",
                                                  "lesson_seconds", "alerts_in_lesson")},
            "score_meaning": "below 50 = less attentive than classmates; sustained = below 40 for 3 s; "
                             "sudden = fell 20+ points within 2 s",
        }
        key = ("advise", json.dumps(payload, sort_keys=True))
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        out = self._call(COACH_SYSTEM, json.dumps(payload, indent=1))
        out = {k: str(out.get(k, "")).strip() for k in
               ("explanation", "teaching_recommendation", "intervention_suggestion", "confidence", "source")}
        with self._lock:
            self._cache[key] = out
        return out

    def advise_group(self, group: dict, context: dict) -> dict:
        """Advice for one seat zone. `group`: zone, students, mean, pct_low, alerts, weakest_time_s."""
        keep = ("zone", "students", "mean", "pct_low", "alerts", "weakest_time_s", "weakest_score")
        payload = {"group": {k: group.get(k) for k in keep},
                   "class": {k: context.get(k) for k in ("students_tracked", "class_mean_score",
                                                         "share_low_percent", "lesson_seconds")},
                   "other_groups": [{k: g.get(k) for k in ("zone", "mean", "pct_low")}
                                    for g in (context.get("groups") or [])][:9]}
        key = ("group", json.dumps(payload, sort_keys=True))
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        out = self._call(GROUP_SYSTEM, json.dumps(payload, indent=1))
        out = {k: str(out.get(k, "")).strip() for k in
               ("explanation", "teaching_recommendation", "intervention_suggestion", "confidence", "source")}
        with self._lock:
            self._cache[key] = out
        return out

    def summarise(self, lesson: dict) -> dict:
        """Lesson summary. `lesson`: title-free stats, timeline samples and alert list (anonymised)."""
        key = ("summary", json.dumps(lesson, sort_keys=True))
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        out = self._call(SUMMARY_SYSTEM, json.dumps(lesson, indent=1))
        clean = {"summary": str(out.get("summary", "")).strip(),
                 "moments": [str(m) for m in (out.get("moments") or [])][:3],
                 "suggestions": [str(s) for s in (out.get("suggestions") or [])][:3],
                 "caveat": str(out.get("caveat", "")).strip(), "source": out.get("source")}
        with self._lock:
            self._cache[key] = clean
        return clean


def _parse_json(text: str) -> dict:
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("LLM reply contained no JSON object")
    return json.loads(m.group(0))


def lesson_digest(payload: dict, max_points: int = 24) -> dict:
    """Anonymised lesson statistics from a dashboard payload (no title, file names or images)."""
    tl = payload.get("timeline") or []
    step = max(1, len(tl) // max_points)
    samples = [{"t": p[0], "class_mean": p[1], "pct_low": p[2]} for p in tl[::step]]
    alerts = [{"t": a.get("t"), "student_track": a.get("student"), "kind": a.get("kind"), "cue": a.get("cue")}
              for a in (payload.get("alerts") or [])][:20]
    cues = {}
    for s in payload.get("students") or []:
        cues[s.get("cue", "")] = cues.get(s.get("cue", ""), 0) + 1
    from attention_pipeline.zones import zone_stats

    z = zone_stats(payload)
    for a in alerts:
        a["seat_zone"] = z["student_zone"].get(int(a["student_track"])) if a.get("student_track") is not None else None
    groups = [{k: g[k] for k in ("zone", "students", "mean", "pct_low", "alerts", "weakest_time_s")} for g in z["zones"]]
    return {"lesson_seconds": payload.get("duration"), "students_tracked": payload.get("students_tracked"),
            "class_mean_score": payload.get("class_mean"), "share_low_percent": payload.get("low_share"),
            "timeline_samples": samples, "alerts": alerts, "most_common_cues": cues, "groups": groups}


def payload_context(payload: dict) -> dict:
    """Anonymised class-level context for one alert."""
    return {"students_tracked": payload.get("students_tracked"), "class_mean_score": payload.get("class_mean"),
            "share_low_percent": payload.get("low_share"), "lesson_seconds": payload.get("duration"),
            "alerts_in_lesson": len(payload.get("alerts") or [])}


def enrich_payload(payload: dict, advisor: "LLMAdvisor | None" = None, max_alerts: int | None = None,
                   workers: int = 4) -> dict:
    """Add AI coach advice to an analysed lesson, in place.

    Each of the first `max_alerts` alerts gets an `ai` field and the payload gets `ai_summary`.
    Rule-based advice is never removed. Without an API key, or if a call fails, the lesson keeps
    its rule-based advice and `payload["ai_status"]` says why. Returns a small report.
    """
    from concurrent.futures import ThreadPoolExecutor

    advisor = advisor or LLMAdvisor.from_config()
    cfg = yaml.safe_load((ROOT / "configs" / "pipeline.yaml").read_text(encoding="utf-8")).get("llm", {}) or {}
    max_alerts = int(cfg.get("max_alert_advice", 10)) if max_alerts is None else max_alerts
    status = advisor.status()
    if not status["available"]:
        payload["ai_status"] = {"used": False, "reason": status["reason"]}
        return {"used": False, "reason": status["reason"], "advised": 0, "failed": 0}

    alerts = payload.get("alerts") or []
    ctx = payload_context(payload)
    targets = list(range(min(len(alerts), max_alerts)))
    failed = 0

    from attention_pipeline.zones import zone_stats

    zmap = zone_stats(payload)["student_zone"]

    def one(i):
        a = alerts[i]
        info = {k: a.get(k) for k in ("t", "student", "kind", "score", "cue")}
        info["zone"] = zmap.get(int(a["student"])) if a.get("student") is not None else None
        return i, advisor.advise(info, ctx)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(one, i) for i in targets]
        futures.append(pool.submit(lambda: ("summary", advisor.summarise(lesson_digest(payload)))))
        for f in futures:
            try:
                key, val = f.result()
            except Exception:  # keep the rule-based advice for this alert
                failed += 1
                continue
            if key == "summary":
                payload["ai_summary"] = val
            else:
                alerts[key]["ai"] = val
    advised = sum(1 for a in alerts if a.get("ai"))
    payload["ai_status"] = {"used": True, "provider": status["provider"], "model": status["model"],
                            "advised_alerts": advised, "total_alerts": len(alerts), "failed_calls": failed}
    return {"used": True, "advised": advised, "failed": failed, "summary": "ai_summary" in payload}
