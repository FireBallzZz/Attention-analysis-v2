"""Add AI coach advice to lessons that were analysed before the LLM step existed.

Enriches the dashboard demo videos (dashboard/defence/data.js) and every saved upload
(runs/defence_uploads/*.json) with per-alert AI advice and a lesson summary. Needs
ANTHROPIC_API_KEY or OPENAI_API_KEY in the environment; only anonymised numbers are sent.

    python scripts/add_ai_advice.py              # demos and uploads
    python scripts/add_ai_advice.py --redo       # replace advice that is already there
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from attention_pipeline.llm_advisor import LLMAdvisor, enrich_payload  # noqa: E402

DATA = ROOT / "dashboard" / "defence" / "data.js"
UPLOADS = ROOT / "runs" / "defence_uploads"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    advisor = LLMAdvisor.from_config()
    st = advisor.status()
    if not st["available"]:
        sys.exit(st["reason"])
    print(f"AI coach: {st['provider']} / {st['model']}")

    def todo(p):
        return args.redo or not p.get("ai_summary")

    s = DATA.read_text(encoding="utf-8")
    data = json.loads(s[s.index("=") + 1:s.rindex(";")])
    for p in data.get("demos", []):
        if todo(p):
            r = enrich_payload(p, advisor)
            print(f"  demo {p['title']}: {r.get('advised', 0)} alerts advised, {r.get('failed', 0)} failed")
    DATA.write_text("window.DASH = " + json.dumps(data, indent=1) + ";\n", encoding="utf-8")

    for f in sorted(UPLOADS.glob("*.json")) if UPLOADS.exists() else []:
        p = json.loads(f.read_text(encoding="utf-8"))
        if todo(p):
            r = enrich_payload(p, advisor)
            f.write_text(json.dumps(p), encoding="utf-8")
            print(f"  upload {p.get('title')}: {r.get('advised', 0)} alerts advised, {r.get('failed', 0)} failed")


if __name__ == "__main__":
    main()
