"""Analyse a classroom video with the final model.

    python analyse_video.py "path/to/classroom.mp4"
    python analyse_video.py "path/to/classroom.mp4" --out results/

Writes <out>/<name>_annotated.mp4 (H.264 overlay: box, score and cue per student)
and <out>/<name>_scores.jsonl (per frame, per student: score, cue, components),
and prints a short summary. Uses configs/pipeline.yaml (class-relative motion +
hard-evidence rules + study protection).

Then writes <out>/<name>_ai_advice.json: every alert with its rule-based advice and,
when ANTHROPIC_API_KEY or OPENAI_API_KEY is set, the AI coach's advice and a lesson
summary (only anonymised numbers are sent). Skip it with --no-llm.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("video")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seconds", type=float, default=None, help="only analyse the first N seconds")
    ap.add_argument("--no-llm", action="store_true", help="skip the AI coach advice step")
    args = ap.parse_args()

    from video_processor import JobResult, VideoProcessor

    src = Path(args.video).resolve()
    if not src.exists():
        sys.exit(f"Video not found: {src}")
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    name = src.stem.replace(" ", "_")
    job = JobResult(job_id=name, input_name=src.name, input_path=str(src), queued_at=time.time())
    VideoProcessor().run(job, src, out / f"{name}_annotated.mp4", out / f"{name}_scores.jsonl", max_seconds=args.seconds)
    if job.status != "done":
        sys.exit(f"Failed: {job.error}")
    r = job.to_dict()["results"]
    print(f"\n{src.name}: {r['students_tracked']} students tracked | mean score {r['mean_score']:.1f} | "
          f"{r['attentive_pct']:.1f}% of observations HIGH | {len(r['drop_events'])} teacher alerts")
    print(f"Output video : {out / (name + '_annotated.mp4')}")
    print(f"Scores (JSONL): {out / (name + '_scores.jsonl')}")
    if not args.no_llm:
        write_ai_advice(name, out)


def write_ai_advice(name: str, out: Path) -> None:
    """Alerts with rule-based and AI coach advice, plus a lesson summary -> <name>_ai_advice.json."""
    import json

    from attention_pipeline.llm_advisor import LLMAdvisor, enrich_payload
    from dashboard_payload import build_payload

    payload = build_payload(key=name, title=name, room="cli", labelled=False, jsonl=out / f"{name}_scores.jsonl",
                            video_url="", poster_url="", frame_size=(0, 0))
    advisor = LLMAdvisor.from_config()
    report = enrich_payload(payload, advisor)
    keep = ("t", "student", "kind", "score", "cue", "recommendation", "suggestion", "ai")
    doc = {"lesson": {k: payload.get(k) for k in ("duration", "students_tracked", "class_mean", "low_share")},
           "ai_status": payload.get("ai_status"), "ai_summary": payload.get("ai_summary"),
           "alerts": [{k: a.get(k) for k in keep if k in a} for a in payload.get("alerts", [])]}
    path = out / f"{name}_ai_advice.json"
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    if report["used"]:
        print(f"AI advice    : {path}  ({report['advised']} alerts advised, {report['failed']} failed calls)")
        s = payload.get("ai_summary")
        if s:
            print("\nAI lesson summary:\n  " + s["summary"])
            for tip in s.get("suggestions", []):
                print("  - " + tip)
    else:
        print(f"AI advice    : off ({report['reason']}) - rule-based advice saved to {path}")


if __name__ == "__main__":
    main()
