"""End-to-end orchestration: frame -> pose+track -> gate -> zones/dwell -> behavior ->
event log + annotated video. Time is always video time (frame_idx / source_fps)."""
import json
import os
import platform
import time
from collections import Counter, deque

import cv2
import torch

from app.analytics.behavior import UNKNOWN, BehaviorClassifier
from app.analytics.dwell_time import DwellTracker
from app.analytics.trajectory import TrajectoryStore
from app.analytics.zone_manager import ZoneManager
from app.detection.detector import PoseTrackerModel
from app.events.event_logger import EventLogger
from app.tracking.tracker import TrackGate
from app.utils.preprocess import apply_clahe
from app.utils.timing import StageTimer
from app.utils.video_reader import VideoReader, fmt_timestamp
from app.visualization import annotator as viz


def short_zone(name: str) -> str:
    return name.split(" - ")[0]


def run(cfg: dict, max_frames=None) -> dict:
    v, m, a = cfg["video"], cfg["model"], cfg["analytics"]
    out = cfg.get("output", {})
    json_path = out.get("events_json", "output/events.json")
    csv_path = out.get("events_csv", "output/events.csv")
    summary_path = out.get("summary", "output/run_summary.json")
    limit = max_frames if max_frames is not None else v.get("frame_limit", 0)

    reader = VideoReader(v["source"])
    model = PoseTrackerModel(m["weights"], m["tracker"], m["confidence"], m["imgsz"], m["device"])
    zones = ZoneManager.from_config(cfg["zones"])
    print(f"source: {v['source']} | zones: {zones.names} | weights: {m['weights']}")
    dwell = DwellTracker(zones.names, a["enter_frames"], a["exit_frames"], a["track_loss_grace_sec"])
    traj = TrajectoryStore(a["trajectory_length"])
    gate = TrackGate(a.get("min_track_frames", 10))
    beh = BehaviorClassifier(
        window_sec=a["behavior_window_sec"], walk_speed=a["walk_speed_bbox_per_sec"],
        loiter_sec=a["loitering_threshold_sec"], smooth_frames=a.get("behavior_smooth_frames", 15),
        min_height_px=a.get("min_bbox_height_px", 40), min_kpt_conf=a.get("min_keypoint_conf", 0.5),
        hand_raise_enabled=a.get("hand_raise_enabled", False),
        hand_raise_frames=a.get("hand_raise_frames", 8),
        min_votes=a.get("behavior_min_votes", 5))
    logger = EventLogger(json_path, csv_path)
    debug = a.get("debug", False)
    use_clahe = cfg.get("preprocess", {}).get("clahe", False)
    draw_skel = cfg.get("overlay", {}).get("skeleton", False)

    os.makedirs(os.path.dirname(v["output"]) or ".", exist_ok=True)
    writer = cv2.VideoWriter(v["output"], cv2.VideoWriter_fourcc(*"mp4v"),
                             reader.fps, (reader.width, reader.height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create output video: {v['output']}")

    timer = StageTimer()
    frame_times = deque(maxlen=30)
    life = Counter()
    label_changes = Counter()
    n, t_start = 0, time.perf_counter()
    try:
        for idx, t_sec, frame in reader.frames(limit):
            t_frame = time.perf_counter()

            with timer.stage("pose_detect_track"):
                all_tracks, _ = model.infer(apply_clahe(frame) if use_clahe else frame)

            with timer.stage("analytics"):
                confirmed = gate.update([t.track_id for t in all_tracks])
                tracks = [t for t in all_tracks if t.track_id in confirmed]
                conf_map = {t.track_id: t.conf for t in tracks}

                present = {t.track_id: zones.zones_containing(t.foot_point) for t in tracks}
                for ev in dwell.update(t_sec, present):
                    logger.log_zone_event(ev, conf_map.get(ev.track_id))
                    print(f"[{fmt_timestamp(ev.t_sec)}] ID {ev.track_id} {ev.kind} {ev.zone} "
                          f"(dwell {ev.dwell_sec:.1f}s)")

                render, occupancy = [], Counter()
                for tr in tracks:
                    life[tr.track_id] += 1
                    inside = dwell.zones_inside(tr.track_id)
                    for z in inside:
                        occupancy[z] += 1
                    label, changed = beh.update(tr, t_sec, inside)
                    if changed:
                        zone = inside[0] if inside else None
                        d = dwell.dwell(tr.track_id, zone, t_sec) if zone else 0.0
                        logger.log_action(t_sec, tr.track_id, label, zone, d, tr.conf)
                        if label != UNKNOWN:
                            label_changes[label] += 1
                            print(f"[{fmt_timestamp(t_sec)}] ID {tr.track_id} action -> {label}")
                    traj.add(tr.track_id, tr.center, idx)
                    render.append((tr, label, inside))
                traj.prune(idx)
                beh.prune(t_sec)

            with timer.stage("overlay_write"):
                viz.draw_zones(frame, zones)
                for tr, label, inside in render:
                    viz.draw_trail(frame, traj.get(tr.track_id))
                    head = f"ID {tr.track_id} {label}"
                    if debug:
                        head += f" v={beh.speed(tr.track_id):.2f}"
                    lines = [head] + [f"{short_zone(z)}: {dwell.dwell(tr.track_id, z, t_sec):.1f}s"
                                      for z in inside]
                    viz.draw_track(frame, tr, lines, viz.label_color(label))
                    if draw_skel:
                        viz.draw_skeleton(frame, tr, a.get("min_keypoint_conf", 0.5))
                fps_roll = len(frame_times) / sum(frame_times) if frame_times else 0.0
                zone_txt = " | ".join(f"{short_zone(z)}: {occupancy.get(z, 0)}" for z in zones.names)
                viz.draw_hud(frame, [f"FPS {fps_roll:.1f} | t={fmt_timestamp(t_sec)} | people={len(tracks)}",
                                     f"In zone -> {zone_txt}"])
                writer.write(frame)

            timer.frame_done()
            n += 1
            frame_times.append(time.perf_counter() - t_frame)
            if n % 100 == 0:
                print(f"{n} frames | {n / (time.perf_counter() - t_start):.1f} proc FPS")
    finally:
        reader.release()
        writer.release()

    for ev in dwell.finalize():
        logger.log_zone_event(ev)
        print(f"[{fmt_timestamp(ev.t_sec)}] ID {ev.track_id} {ev.kind} {ev.zone} "
              f"(dwell {ev.dwell_sec:.1f}s) [video end]")
    n_events = logger.close()

    elapsed = time.perf_counter() - t_start
    summary = {
        "source": {"path": v["source"], "fps": reader.fps,
                   "resolution": [reader.width, reader.height], "frames_processed": n},
        "hardware": {"device": str(model.device), "processor": platform.processor(),
                     "platform": platform.platform(),
                     "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
        "model": {"weights": m["weights"], "tracker": m["tracker"],
                  "confidence": m["confidence"], "imgsz": m["imgsz"]},
        "processing_fps": round(n / elapsed, 2),
        "stage_ms_per_frame": timer.ms_per_frame(),
        "confirmed_ids": len(life),
        "events_logged": n_events,
        "action_label_changes": dict(label_changes),
    }
    os.makedirs(os.path.dirname(summary_path) or ".", exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nframes: {n} | proc FPS: {summary['processing_fps']} | source FPS: {reader.fps:.2f} "
          f"| device: {model.device}")
    print("stage ms/frame:", summary["stage_ms_per_frame"])
    print(f"confirmed IDs: {len(life)} | events logged: {n_events} | actions: {dict(label_changes)}")
    print(f"Saved: {v['output']}, {json_path}, {csv_path}, {summary_path}")
    return summary
