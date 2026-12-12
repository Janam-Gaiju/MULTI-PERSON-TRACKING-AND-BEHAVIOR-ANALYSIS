"""Compare tracker configs on the same clip with ground-truth-free proxies.
Usage:
  python tools/compare_trackers.py --frames 500 --trackers config/bytetrack_custom.yaml config/botsort_custom.yaml
Writes output/tracker_comparison.csv. Remember: proxies, not IDF1.
"""
import argparse
import csv
import os
import time

import yaml

from app.detection.detector import PoseTrackerModel
from app.tracking.tracker import TrackGate
from app.utils.id_metrics import IDRecorder, handover_pairs, lifespan_stats
from app.utils.video_reader import VideoReader, fmt_timestamp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--frames", type=int, default=500)
    ap.add_argument("--trackers", nargs="+", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    v, m, a = cfg["video"], cfg["model"], cfg["analytics"]
    rows = []
    for tcfg in args.trackers:
        reader = VideoReader(v["source"])
        model = PoseTrackerModel(m["weights"], tcfg, m["confidence"], m["imgsz"], m["device"])
        gate, rec = TrackGate(a.get("min_track_frames", 10)), IDRecorder()
        n, t0 = 0, time.perf_counter()
        for idx, _, frame in reader.frames(args.frames):
            tracks, _ = model.infer(frame)
            ok = gate.update([t.track_id for t in tracks])
            for t in tracks:
                if t.track_id in ok:
                    rec.add(idx, t)
            n += 1
        reader.release()
        fps = n / (time.perf_counter() - t0)
        pairs = handover_pairs(rec.rec, reader.fps, n, frame_wh=(reader.width, reader.height))
        interior = [p for p in pairs if not p["near_edge"]]
        row = {"tracker": tcfg, "frames": n, "proc_fps": round(fps, 2),
               **lifespan_stats(rec.rec, reader.fps),
               "handover_proxy": len(pairs), "handover_interior": len(interior)}
        rows.append(row)
        print(row)
        name = os.path.splitext(os.path.basename(tcfg))[0]
        with open(f"output/handovers_{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["old_id", "new_id", "t_end_sec", "t_start_sec",
                                              "gap_sec", "dist_px", "x", "y", "near_edge"])
            w.writeheader()
            w.writerows(pairs)
        print(f"\nSuspected ID switches in the INTERIOR (check these in the video), {name}:")
        for p in interior[:15]:
            print(f"  {fmt_timestamp(p['t_end_sec'])}  ID {p['old_id']} ended at ({p['x']},{p['y']}) "
                  f"-> ID {p['new_id']} started {p['gap_sec']}s later, {p['dist_px']}px away")

    with open("output/tracker_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("Saved: output/tracker_comparison.csv")
    print("Now WATCH both tracked videos around crossings before trusting any number.")


if __name__ == "__main__":
    main()
