"""Group-wise attention: split the class into a 3 x 3 grid of seat zones.

Rows are front / middle / back and columns left / centre / right, as seen from the
camera. Cut points are the tertiles of the students' positions (not fixed thirds of
the frame), so every zone holds students even when the class sits in one part of
the image. The front row is the bottom of the image (closest to a front camera).

The dashboard computes the same zones in JavaScript; keep the two in step.
"""
from __future__ import annotations

import numpy as np

ROWS = ("Back", "Middle", "Front")      # top of the image -> bottom
COLS = ("left", "centre", "right")


def _tertile(values: list[float]) -> list[int]:
    if not values:
        return []
    a, b = np.quantile(values, [1 / 3, 2 / 3])
    return [0 if v <= a else 1 if v <= b else 2 for v in values]


def zone_name(row: int, col: int) -> str:
    return f"{ROWS[row]} {COLS[col]}"


def zone_stats(payload: dict, bin_s: float | None = None) -> dict:
    """Per-zone attention, time LOW, alerts and the weakest moment, plus a zone x time matrix."""
    seats = payload.get("seats") or []
    if not seats:
        return {"zones": [], "bins": [], "student_zone": {}}
    rows = _tertile([s["cy"] for s in seats])
    cols = _tertile([s["cx"] for s in seats])
    dur = float(payload.get("duration") or max((p[0] for s in seats for p in s.get("series", [])), default=1.0))
    bin_s = bin_s or max(0.5, round(dur / 40 * 2) / 2)
    nb = max(1, int(np.ceil(dur / bin_s)))
    student_zone = {}
    groups: dict[tuple[int, int], list[dict]] = {}
    for s, r, c in zip(seats, rows, cols):
        groups.setdefault((r, c), []).append(s)
        student_zone[int(s["id"])] = zone_name(r, c)
    alerts = payload.get("alerts") or []
    zones = []
    for (r, c), members in sorted(groups.items()):
        cells = [[] for _ in range(nb)]
        for s in members:
            for t, v in s.get("series", []):
                cells[min(nb - 1, int(t // bin_s))].append(v)
        series = [round(float(np.mean(x)), 1) if x else None for x in cells]
        valid = [(i, v) for i, v in enumerate(series) if v is not None]
        worst = min(valid, key=lambda iv: iv[1]) if valid else None
        ids = {int(s["id"]) for s in members}
        zones.append({
            "zone": zone_name(r, c), "row": r, "col": c, "students": len(members),
            "mean": round(float(np.mean([s["mean"] for s in members])), 1),
            "pct_low": round(float(np.mean([s["low_pct"] for s in members])), 1),
            "alerts": sum(1 for a in alerts if int(a.get("student", -1)) in ids),
            "weakest_time_s": round(worst[0] * bin_s, 1) if worst else None,
            "weakest_score": worst[1] if worst else None,
            "series": series,
        })
    return {"zones": zones, "bins": [round(i * bin_s, 1) for i in range(nb)], "bin_s": bin_s,
            "student_zone": student_zone}
