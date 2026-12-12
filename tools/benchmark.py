"""Repeatable benchmark: runs the full pipeline N times, reports median + range.
Usage:
  python -m tools.benchmark --frames 500 --runs 3
  python -m tools.benchmark --frames 500 --runs 3 --weights yolo11n-pose.onnx --tag onnx
Close other apps first. Writes output/benchmark_<tag>.json and .md (paste the .md into the README).
"""
import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def build_table(results: list, frames: int) -> str:
    fps = [r["processing_fps"] for r in results]
    stage_names = list(results[0]["stage_ms_per_frame"].keys())
    med = {k: statistics.median(r["stage_ms_per_frame"][k] for r in results) for k in stage_names}
    total_ms = sum(med.values())
    hw, src, mdl = results[0]["hardware"], results[0]["source"], results[0]["model"]

    lines = [
        f"**Hardware:** device `{hw['device']}`, processor `{hw['processor']}`, GPU `{hw['gpu']}`  ",
        f"**Source:** {src['resolution'][0]}x{src['resolution'][1]} @ {src['fps']:.1f} FPS  ",
        f"**Model:** `{mdl['weights']}` imgsz {mdl['imgsz']}, tracker `{mdl['tracker']}`  ",
        f"**Runs:** {len(results)} x {frames} frames (full pipeline incl. overlay + video write)  ",
        f"**Processing FPS:** median {statistics.median(fps):.1f} (min {min(fps):.1f}, max {max(fps):.1f})",
        "",
        "| Stage | median ms/frame | share |",
        "|---|---|---|",
    ]
    for k in stage_names:
        lines.append(f"| {k} | {med[k]:.2f} | {100 * med[k] / total_ms:.0f}% |")
    lines.append(f"| **sum of stages** | **{total_ms:.2f}** | 100% |")
    lines.append("")
    lines.append("_Frame decoding is not timed in a stage, so 1000/FPS is slightly larger than the sum._")
    return "\n".join(lines)


def main():
    import copy
    import yaml
    from app.pipeline import run

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--frames", type=int, default=500)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--tracker", default=None)
    ap.add_argument("--tag", default="baseline")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    cfg = copy.deepcopy(cfg)
    if args.weights:
        cfg["model"]["weights"] = args.weights
    if args.tracker:
        cfg["model"]["tracker"] = args.tracker
    cfg["video"]["output"] = "output/_bench.mp4"
    cfg["output"] = {"events_json": "output/_bench_events.json",
                     "events_csv": "output/_bench_events.csv",
                     "summary": "output/_bench_summary.json"}

    results = []
    for i in range(args.runs):
        print(f"\n=== benchmark run {i + 1}/{args.runs} ===")
        results.append(run(cfg, args.frames))

    table = build_table(results, args.frames)
    with open(f"output/benchmark_{args.tag}.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(f"output/benchmark_{args.tag}.md", "w", encoding="utf-8") as f:
        f.write(table + "\n")
    print("\n" + table)
    print(f"\nSaved: output/benchmark_{args.tag}.md / .json")
    print("Also write your real CPU model name (Task Manager > Performance > CPU) in the README.")


if __name__ == "__main__":
    main()
