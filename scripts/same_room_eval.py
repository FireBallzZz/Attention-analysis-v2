"""Same classroom, same students: how accurate is the system when it may learn from
the class it is tested on?

Within each labelled video, the first X% of the lesson (by time) is used to fit and the
rest is used to test, with a 2-second gap so that test windows never overlap training
windows. Same room, same camera, same students, later moments: the "teacher labels
the first minutes of their own class" setting.

Variants (all fitted on the training part of the same video only):
  final score, own cut-off   the deployed score; only the HIGH/LOW cut-off is chosen on
                             the training part
  learned on components      gradient boosting on every live component (motion, SCB 6,
                             DAiSEE + aux, BiGRU, rubric, phone-on-crop)

Input: data/processed/pipeline_components.npz + phone_crop_conf.npy (live pipeline).
    python scripts/same_room_eval.py
Writes reports/improvement/same_room.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
NAMES = {"clip_004": "clip 007", "clip_001": "clip 001", "11": "video 11", "non_attentive_1": "non attentive 1 (staged)",
         "test_8": "Test 8", "rajon": "Rajon (Room D)"}


def metrics(y, s, cut):
    pr = (s >= cut).astype(int)
    return {"n": int(len(y)), "balacc": balanced_accuracy_score(y, pr), "acc": accuracy_score(y, pr),
            "macro_f1": f1_score(y, pr, average="macro"),
            "auc": roc_auc_score(y, s) if len(np.unique(y)) == 2 else float("nan"), "always_high": float(y.mean())}


def best_cut(y, s):
    grid = np.unique(np.quantile(s, np.linspace(0.02, 0.98, 97)))
    return max(grid, key=lambda c: balanced_accuracy_score(y, (s >= c).astype(int)))


def main():
    d = np.load(ROOT / "data/processed/pipeline_components.npz", allow_pickle=True)
    phone = np.load(ROOT / "data/processed/phone_crop_conf.npy")
    y, video, t = d["label"].astype(int), d["video"], d["t"].astype(float)
    m = d["motion"].astype(float)
    scb = np.stack(d["scb"]).astype(float)
    study = scb[:, :3].max(1)
    final = np.where(study >= 0.3, np.maximum(m, 50.001), m)
    final = np.where(phone >= 0.25, np.minimum(final, 30.0), final)
    num = lambda k: np.array([np.nan if v is None else v for v in d[k]], dtype=float)
    aux = np.array([np.full(4, np.nan) if v is None else np.asarray(v, float)[:4] for v in d["daisee_aux"]])
    X = np.column_stack([m, scb, num("daisee"), aux, num("neural"), d["rubric"].astype(float), phone])

    out = {}
    for frac in (0.3, 0.5):
        res = {"final_own_cut": {}, "learned_components": {}}
        for v in NAMES:
            k = np.where(video == v)[0]
            if not len(k):
                continue
            t0, t1 = t[k].min(), t[k].max()
            split = t0 + frac * (t1 - t0)
            tr, te = k[t[k] < split], k[t[k] >= split + 2.0]
            if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
                continue
            res["final_own_cut"][v] = metrics(y[te], final[te], best_cut(y[tr], final[tr]))
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, class_weight="balanced",
                                                 random_state=0).fit(X[tr], y[tr])
            p_tr, p_te = clf.predict_proba(X[tr])[:, 1], clf.predict_proba(X[te])[:, 1]
            res["learned_components"][v] = metrics(y[te], p_te, 0.5)
        for name, per in res.items():
            real = {v: r for v, r in per.items() if v != "non_attentive_1"}
            res[name] = {"per_video": per,
                         "mean_all": {q: float(np.nanmean([r[q] for r in per.values()])) for q in ("balacc", "acc", "macro_f1", "auc", "always_high")},
                         "mean_real_videos": {q: float(np.nanmean([r[q] for r in real.values()])) for q in ("balacc", "acc", "macro_f1", "auc", "always_high")}}
        out[f"first_{int(frac * 100)}pct"] = res
        print(f"\n=== train on first {int(frac * 100)}% of each video, test on the rest (2 s gap) ===")
        for name, r in res.items():
            print(f"  {name}")
            for v, q in r["per_video"].items():
                print(f"    {NAMES[v]:26s} n={q['n']:5d} balacc {q['balacc']:.3f} acc {q['acc']:.3f} AUC {q['auc']:.3f} always-HIGH {q['always_high']:.3f}")
            for lab in ("mean_all", "mean_real_videos"):
                q = r[lab]
                print(f"    {lab:26s}         balacc {q['balacc']:.3f} acc {q['acc']:.3f} AUC {q['auc']:.3f} always-HIGH {q['always_high']:.3f}")
    rnd = lambda o: {k: rnd(v) for k, v in o.items()} if isinstance(o, dict) else (round(o, 4) if isinstance(o, float) else o)
    (ROOT / "reports/improvement/same_room.json").write_text(json.dumps(rnd(out), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
