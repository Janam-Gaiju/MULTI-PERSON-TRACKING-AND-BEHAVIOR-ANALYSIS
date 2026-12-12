"""Rank candidate demo windows from events.json so the cut shows what the assignment asks for:
a Loitering label, complete zone visits with dwell time, both zones, behavior variety.
Usage: python tools/pick_demo_window.py [output/events.json] [--window 50] [--min-visit 2.0]
Clip length is read from output/run_summary.json when present.
"""
import argparse
import json
import os
from collections import defaultdict


def to_sec(ts):
    h, m, s = ts.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def build_visits(recs):
    """Pair zone_enter/zone_exit per (track, zone) -> [(zone, track, t_enter, t_exit)]."""
    open_, visits = {}, []
    for r in sorted(recs, key=lambda r: to_sec(r["timestamp"])):
        key = (r["track_id"], r["zone"])
        t = to_sec(r["timestamp"])
        if r.get("event_type") == "zone_enter":
            open_[key] = t
        elif r.get("event_type") == "zone_exit" and key in open_:
            visits.append((r["zone"], r["track_id"], open_.pop(key), t))
    return visits


def score_window(start, end, recs, visits, min_visit, lead=3.0):
    loiter = [r for r in recs if r.get("event_type") == "loitering_start"
              and start <= to_sec(r["timestamp"]) <= end - lead]   # needs time on screen
    good = [v for v in visits if v[2] >= start and v[3] <= end and v[3] - v[2] >= min_visit]
    zones = {v[0] for v in good}
    actions = {r["action"] for r in recs
               if r.get("event_type") in ("action_change", "loitering_start")
               and start <= to_sec(r["timestamp"]) <= end}
    n_events = sum(1 for r in recs if start <= to_sec(r["timestamp"]) <= end)
    score = (10 * min(len(loiter), 2) + 3 * min(len(good), 4) + 2 * len(zones)
             + len(actions) + min(n_events, 60) * 0.05)
    return score, len(loiter), len(good), sorted(z.split(" - ")[0] for z in zones), sorted(actions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("events", nargs="?", default="output/events.json")
    ap.add_argument("--window", type=float, default=50.0)
    ap.add_argument("--min-visit", type=float, default=2.0)
    ap.add_argument("--summary", default="output/run_summary.json")
    a = ap.parse_args()

    recs = json.load(open(a.events, encoding="utf-8"))
    if os.path.exists(a.summary):
        s = json.load(open(a.summary, encoding="utf-8"))["source"]
        duration = s["frames_processed"] / s["fps"]
    else:
        duration = max(to_sec(r["timestamp"]) for r in recs) + 10
    visits = build_visits(recs)

    window = min(a.window, duration)
    starts = [float(s) for s in range(0, int(max(0.0, duration - window)) + 1)]
    ranked = sorted(((score_window(s, s + window, recs, visits, a.min_visit), s) for s in starts),
                    key=lambda x: (-x[0][0], x[1]))

    print(f"clip length {duration:.1f}s, window {window:.0f}s, {len(visits)} complete zone visits total\n")
    shown = []
    for (sc, loit, vis, zones, acts), s in ranked:
        if any(abs(s - t) < window / 2 for t in shown):      # keep suggestions distinct
            continue
        shown.append(s)
        print(f"Rank {len(shown)}: start {s:.0f}s  end {s + window:.0f}s | score {sc:.1f} | "
              f"loitering {loit} | zone visits >= {a.min_visit:.0f}s: {vis} | zones {zones} | actions {acts}")
        print(f"  python tools/cut_video.py output/annotated_demo.mp4 output/demo_final.mp4 "
              f"--start {s:.0f} --duration {window:.0f}")
        print(f"  ffmpeg -y -ss {s:.0f} -i output\\annotated_demo.mp4 -t {window:.0f} -vcodec libx264 "
              f"-crf 26 -preset medium -pix_fmt yuv420p output\\demo_final.mp4")
        if len(shown) == 3:
            break
    print("\nWatch the chosen cut: the score only tells you the log contains these events.")


if __name__ == "__main__":
    main()