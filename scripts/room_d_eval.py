"""Evaluate the final model with the fourth labelled classroom (Room D, "Rajon", frames 0-997).

Inputs: data/processed/pipeline_components.npz (live pipeline, collected with the
3-room rule in backups/before_room_D/motion_rule_v1.json) and phone_crop_conf.npy.

Reports
  A. Room D scored by the 3-room model (never saw Room D) at the deployed cut-off 50:
     a fully unseen-classroom result.
  B. Strict leave-one-classroom-out over 4 rooms (cut-off chosen on the other 3 rooms),
     with the 3-room rule's scores and with the refitted 4-room rule's scores
     (scores converted exactly: score -> P -> z -> new P -> new score).
  C. The previous 3-room strict result on the same data, for comparison.

    python scripts/room_d_eval.py
Writes reports/improvement/room_d.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
OLD = json.loads((ROOT / "backups/before_room_D/motion_rule_v1.json").read_text())
# 4-room refit with the same 1.6 s window, so scores convert exactly
NEW = json.loads((ROOT / "checkpoints/motion_rule_candidate_4room_1p6s.json").read_text())


def score_to_z(s, r):
    t = r["threshold"]
    p = np.where(s < 50, s / 50 * t, t + (s - 50) / 50 * (1 - t))
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return (np.log(p / (1 - p)) - r["a"]) / r["b"]


def z_to_score(z, r):
    t = r["threshold"]
    p = 1 / (1 + np.exp(-(r["a"] + r["b"] * z)))
    return np.where(p < t, 50 * p / t, 50 + 50 * (p - t) / (1 - t))


def rules(m, study, phone):
    s = np.where(study >= 0.3, np.maximum(m, 50.001), m)
    return np.where(phone >= 0.25, np.minimum(s, 30.0), s)


def metrics(y, s, cut):
    pr = (s >= cut).astype(int)
    return {"n": int(len(y)), "cut": float(cut), "balacc": balanced_accuracy_score(y, pr), "acc": accuracy_score(y, pr),
            "macro_f1": f1_score(y, pr, average="macro"), "auc": roc_auc_score(y, s),
            "low_recall": float(((pr == 0) & (y == 0)).sum() / max(1, (y == 0).sum())), "always_high": float(y.mean())}


def strict(y, room, s, rooms):
    grid = np.arange(25, 75.5, 0.5)
    per = {}
    for r in rooms:
        cut = max(grid, key=lambda c: np.mean([balanced_accuracy_score(y[room == o], (s[room == o] >= c).astype(int))
                                               for o in rooms if o != r]))
        per[r] = metrics(y[room == r], s[room == r], cut)
    mean = {k: float(np.mean([v[k] for v in per.values()])) for k in ("balacc", "acc", "macro_f1", "auc", "low_recall", "always_high")}
    return per, mean


def rnd(o):
    if isinstance(o, dict):
        return {k: rnd(v) for k, v in o.items()}
    return round(o, 4) if isinstance(o, float) else o


def show(name, per, mean):
    print(f"\n{name}\n  mean: balacc {mean['balacc']:.3f}  acc {mean['acc']:.3f}  macroF1 {mean['macro_f1']:.3f}  "
          f"AUC {mean['auc']:.3f}  LOW recall {mean['low_recall']:.3f}  always-HIGH {mean['always_high']:.3f}")
    for r, v in per.items():
        print(f"  {r:13s} n={v['n']:5d} cut {v['cut']:4.1f}  balacc {v['balacc']:.3f}  acc {v['acc']:.3f}  "
              f"AUC {v['auc']:.3f}  LOWrec {v['low_recall']:.3f}  AH {v['always_high']:.3f}")


def main():
    d = np.load(ROOT / "data/processed/pipeline_components.npz", allow_pickle=True)
    phone = np.load(ROOT / "data/processed/phone_crop_conf.npy")
    y, room = d["label"].astype(int), d["room"]
    study = np.stack(d["scb"]).astype(float)[:, :3].max(1)
    m_old = d["motion"].astype(float)
    m_new = z_to_score(score_to_z(m_old, OLD), NEW)
    s_old, s_new = rules(m_old, study, phone), rules(m_new, study, phone)
    out = {"rule_3room": {k: OLD[k] for k in ("a", "b", "threshold")}, "rule_4room": {k: NEW[k] for k in ("a", "b", "threshold")}}

    k = room == "room_D"
    a = metrics(y[k], s_old[k], 50.0)
    out["A_room_D_unseen_3room_model_cut50"] = a
    print(f"A. Room D, model never saw it, cut 50: balacc {a['balacc']:.3f} acc {a['acc']:.3f} macroF1 {a['macro_f1']:.3f} "
          f"AUC {a['auc']:.3f} LOW recall {a['low_recall']:.3f} always-HIGH {a['always_high']:.3f} (n={a['n']})")

    rooms4 = ["classroom_01", "room_B", "room_C", "room_D"]
    rooms3 = rooms4[:3]
    for name, s in (("B1_strict_4rooms_3room_rule", s_old), ("B2_strict_4rooms_4room_rule", s_new)):
        per, mean = strict(y, room, s, rooms4)
        out[name] = {"per_room": per, "mean": mean}
        show(name, per, mean)
    k3 = np.isin(room, rooms3)
    per, mean = strict(y[k3], room[k3], s_old[k3], rooms3)
    out["C_strict_3rooms_previous"] = {"per_room": per, "mean": mean}
    show("C_strict_3rooms_previous (same data, Room D left out)", per, mean)
    (ROOT / "reports/improvement/room_d.json").write_text(json.dumps(rnd(out), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
