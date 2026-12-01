"""Render each human-labelled video with the CVAT HIGH/LOW labels drawn on every student.

These videos show the HUMAN labels (ground truth), not model predictions; every frame
carries a header saying so. Useful to show examiners what the model is compared against.

    python scripts/render_human_labels.py
Writes runs/final_outputs/human_labels/<video>_human_labels.mp4
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from crop_embeddings import VIDEOS, boxes_by_frame  # noqa: E402

OUT = ROOT / "runs" / "final_outputs" / "human_labels"
GREEN, RED = (60, 190, 60), (40, 40, 220)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for room, label, vfile, xml in VIDEOS:
        bf = boxes_by_frame(ROOT / xml)
        cap = cv2.VideoCapture(str(ROOT / vfile))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        s = h / 720.0  # scale text and lines with resolution
        out = OUT / f"{label}_human_labels.mp4"
        wr = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        idx = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            boxes = bf.get(idx, [])
            nlow = 0
            for tid, lab, (x1, y1, x2, y2) in boxes:
                col = GREEN if lab == 1 else RED
                nlow += lab == 0
                cv2.rectangle(fr, (int(x1), int(y1)), (int(x2), int(y2)), col, max(2, int(2 * s)))
                txt = f"S{tid} {'HIGH' if lab == 1 else 'LOW'}"
                (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s, max(1, int(1.5 * s)))
                cv2.rectangle(fr, (int(x1), int(y1) - th - int(8 * s)), (int(x1) + tw + int(6 * s), int(y1)), col, -1)
                cv2.putText(fr, txt, (int(x1) + int(3 * s), int(y1) - int(5 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s,
                            (255, 255, 255), max(1, int(1.5 * s)), cv2.LINE_AA)
            head = f"HUMAN LABELS (CVAT ground truth) - not model output   |   {room}  {label}   |   " \
                   f"students {len(boxes)}  LOW {nlow}   |   frame {idx}"
            cv2.rectangle(fr, (0, 0), (w, int(34 * s)), (25, 25, 25), -1)
            cv2.putText(fr, head, (int(10 * s), int(23 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (255, 255, 255),
                        max(1, int(1.5 * s)), cv2.LINE_AA)
            wr.write(fr)
            idx += 1
        cap.release(); wr.release()
        print(f"  {label}: {idx} frames -> {out}")


if __name__ == "__main__":
    main()
