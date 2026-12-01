"""Rewrite dashboard/defence/data.js so every headline uses REAL classrooms only.

Test 8 ("room_C") turned out to be an AI-generated clip. This keeps the development
analyses (marked as such in the page) but recomputes the numbers people quote:
  - final model, strict leave-one-classroom-out on Classroom 01, Room B and Room D
  - per-class calibration means over the four real videos
  - room cards from the live evaluation set (student-frames matched to human labels)
and drops Test 8 from the demo videos, the cue table and the identity table.

    python scripts/dashboard_real_rooms.py      (run after build_defence_dashboard.py)
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import room_d_eval as R  # noqa: E402

REAL = ["classroom_01", "room_B", "room_D"]
REAL_VIDEOS = ["clip_004", "clip_001", "11", "non_attentive_1"]
DATA = ROOT / "dashboard" / "defence" / "data.js"


def load():
    s = DATA.read_text(encoding="utf-8")
    return json.loads(s[s.index("=") + 1:s.rindex(";")])


def main():
    d = load()
    c = np.load(ROOT / "data/processed/pipeline_components.npz", allow_pickle=True)
    phone = np.load(ROOT / "data/processed/phone_crop_conf.npy")
    y, room = c["label"].astype(int), c["room"]
    study = np.stack(c["scb"]).astype(float)[:, :3].max(1)
    score = R.rules(c["motion"].astype(float), study, phone)
    k = np.isin(room, REAL)
    per, mean = R.strict(y[k], room[k], score[k], REAL)

    fm = d["final_model"]
    fm["unseen"] = {"balanced_accuracy": mean["balacc"], "accuracy": mean["acc"], "macro_f1": mean["macro_f1"],
                    "roc_auc": mean["auc"], "low_recall": mean["low_recall"], "always_attentive_accuracy": mean["always_high"]}
    fm["per_room"] = {r: {"balacc": v["balacc"], "acc": v["acc"], "macro_f1": v["macro_f1"], "auc": v["auc"],
                          "low_recall": v["low_recall"], "always_high": v["always_high"], "n": v["n"], "cut": v["cut"]}
                      for r, v in per.items()}
    fm["live"] = {v: m for v, m in fm.get("live", {}).items() if v != "test_8"}
    fm["real_only"] = True

    d["rooms"] = {r: {"windows": int((room == r).sum()), "low": int(((room == r) & (y == 0)).sum())} for r in REAL}
    d["human_windows"] = int(k.sum())
    d["human_low"] = int((k & (y == 0)).sum())
    d["unit"] = "student-frames"

    d["demos"] = [x for x in d["demos"] if x.get("room") != "room_C"]
    d["flips"] = [f for f in d["flips"] if f.get("video") != "test_8"]
    d["cross_final"] = [r for r in d["cross_final"] if r.get("room") != "room_C"]

    imp = d["improvement"]
    imp["identity"] = {v: m for v, m in imp["identity"].items() if v != "test_8"}
    cal = json.loads((ROOT / "reports/improvement/calibrated.json").read_text(encoding="utf-8"))
    for key, src in (("30%", "calibrate on first 30% of each video | classroom-behaviour crops (SCB)"),
                     ("50%", "calibrate on first 50% of each video | SCB + head gaze")):
        pv = cal[src]["per_video"]
        rows = [pv[v] for v in REAL_VIDEOS]
        imp["calibrated"][key] = {m: float(np.mean([r[m] for r in rows])) for m in
                                  ("balacc", "acc", "macro_f1", "low_recall", "always_high", "auc")}
        imp["calibrated"][key]["per_video"] = {v: pv[v]["balacc"] for v in REAL_VIDEOS}

    claim = {"claim": "60.2% balanced accuracy on unseen classrooms",
             "truth": "One of the three test rooms (Test 8, \"Room C\") is an AI-generated clip, not a real classroom",
             "fixed": f"Real classrooms only: {mean['balacc'] * 100:.1f}% balanced accuracy, AUC {mean['auc']:.2f}"}
    if not any(c_.get("claim") == claim["claim"] for c_ in d["old_claims"]):
        d["old_claims"].append(claim)

    try:
        out = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", "-p", "no:cacheprovider"],
                             cwd=ROOT, capture_output=True, text=True, timeout=900).stdout.strip().splitlines()[-1]
        import re
        p = re.search(r"(\d+) passed", out)
        f = re.search(r"(\d+) failed", out)
        d["tests"] = {"passed": int(p.group(1)) if p else None, "failed": int(f.group(1)) if f else 0, "summary": out}
    except Exception as exc:  # keep the previous test summary
        print("tests not re-run:", exc)

    DATA.write_text("window.DASH = " + json.dumps(d, indent=1) + ";\n", encoding="utf-8")
    print(f"real-classroom data written: balanced accuracy {mean['balacc']:.3f}, AUC {mean['auc']:.3f}, "
          f"{len(d['demos'])} demo videos, tests {d['tests'].get('passed')}")


if __name__ == "__main__":
    main()
