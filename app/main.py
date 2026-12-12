"""CLI entry point.
  python -m app.main --config config/config_retail.yaml [--source input/new.mp4] [--auto-zones] [--max-frames N]
--source      override video.source from the config (no config editing needed)
--auto-zones  replace the zones with two placeholder zones sized to the video (quick first run)
"""
import argparse

import yaml

from app.analytics.zone_manager import default_zones
from app.pipeline import run
from app.utils.video_reader import VideoReader


def main():
    ap = argparse.ArgumentParser(description="Crowd behavior analytics pipeline")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--max-frames", type=int, default=None, help="0/None = whole video")
    ap.add_argument("--source", default=None, help="override video.source from the config")
    ap.add_argument("--auto-zones", action="store_true",
                    help="use two placeholder zones sized to the video")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.source:
        cfg["video"]["source"] = args.source
    if args.auto_zones:
        probe = VideoReader(cfg["video"]["source"])
        cfg["zones"] = default_zones(probe.width, probe.height)
        probe.release()
        print("NOTE: using placeholder zones (--auto-zones). Redraw with tools/draw_zones.py for real analysis.")
    run(cfg, args.max_frames)


if __name__ == "__main__":
    main()
