"""Low-light evidence on demo_final.mp4 using YOLO detections.
Usage: python tools/lowlight_test.py --frames 500 --step 5
Writes output/lowlight_results.csv and output/lowlight_compare.jpg (side-by-side frame).
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import torch
import yaml
from ultralytics import YOLO

from app.utils.preprocess import apply_clahe, darken
from app.utils.video_reader import VideoReader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--source", default="output/demo_final.mp4")
    ap.add_argument("--frames", type=int, default=500)
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--gain", type=float, default=0.6)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    v, m = cfg["video"], cfg["model"]
    device = (0 if torch.cuda.is_available() else "cpu") if m["device"] == "auto" else m["device"]
    model = YOLO(m["weights"])

    def count(img):
        r = model.predict(img, classes=[0], conf=m["confidence"], imgsz=m["imgsz"],
                          device=device, verbose=False)[0]
        return len(r.boxes), r

    totals = {"original": 0, "dark": 0, "dark+clahe": 0}
    sampled, shown = 0, None
    reader = VideoReader(args.source)
    for idx, _, frame in reader.frames(args.frames):
        if idx % args.step:
            continue
        dark = darken(frame, args.gamma, args.gain)
        fixed = apply_clahe(dark)
        (c0, r0), (c1, r1), (c2, r2) = count(frame), count(dark), count(fixed)
        totals["original"] += c0; totals["dark"] += c1; totals["dark+clahe"] += c2
        sampled += 1
        if shown is None or c0 > shown[0]:
            shown = (c0, [r0.plot(), r1.plot(), r2.plot()], (c0, c1, c2))
    reader.release()

    rows = [{"variant": k, "frames_sampled": sampled, "total_detections": t,
             "mean_per_frame": round(t / max(1, sampled), 2)} for k, t in totals.items()]
    with open("output/lowlight_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)

    if shown:
        panels = []
        for img, label, c in zip(shown[1], ["original", "dark", "dark + CLAHE"], shown[2]):
            img = cv2.resize(img, (int(img.shape[1] * 400 / img.shape[0]), 400))
            cv2.putText(img, f"{label}: {c} people", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            panels.append(img)
        cv2.imwrite("output/lowlight_compare.jpg", cv2.hconcat(panels))
        print("Saved: output/lowlight_compare.jpg")
    print(f"Source: {args.source}")
    print("Report whatever you measure, even if CLAHE does not help.")


if __name__ == "__main__":
    main()
