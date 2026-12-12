# Crowd Behavior Analytics: Detection, Tracking, Zones, Dwell Time and Behavior

A modular Python computer-vision pipeline for indoor surveillance-style video. It detects and tracks
people, measures zone entry/exit and cumulative dwell time, classifies simple behaviors, and produces
an annotated video plus a structured event log.

> **Footage note.** The assignment targets casino-floor video. This project was developed and evaluated
> on a static **retail-store clip with a reception counter** (1270x720, 13.09 FPS, about 111 s), used as
> a **proxy**: the counter area stands in for a gaming table and the staff area stands in for a cashier or
> restricted area. An earlier mall-corridor clip was used for tracker and low-light experiments and is
> labelled wherever its numbers appear.
> Source, license and citation: **TODO: add source, license and citation.** Raw videos are not committed.

---

## 1. Requirement checklist

### Functional modules

| Module | Assignment requirement | Where it is implemented | Evidence |
|---|---|---|---|
| **1. Detection and persistent tracking** | Detect all people, unique persistent Track ID, handle brief occlusion without resetting or swapping IDs | `detection/detector.py`, `tracking/tracker.py`; YOLO11n-pose + ByteTrack, raised `track_buffer`, confirmation gate | Section 8.2 |
| **2. Zones and dwell time** | At least two polygon zones, entry/exit with timestamps, cumulative dwell per Track ID per zone, smooth trajectory trails | `analytics/zone_manager.py`, `dwell_time.py`, `trajectory.py` | Sections 7 and 8.1 |
| **3. Action and behavior recognition** | At least two distinct behaviors per tracked person (for example Standing/Walking, Loitering above a configurable threshold), updating without degrading throughput | `analytics/behavior.py`; Walking, Standing, Loitering, Unknown (Hand Raised optional) | Sections 7 and 8.1 |
| **4. Event logging and overlay** | Annotated video with boxes, IDs, behavior labels, zones, dwell timers, trails and live FPS; `events.json` or `events.csv` in the given schema | `visualization/annotator.py`, `events/event_logger.py` | Sections 7 and 9 |

### Deliverables

| Deliverable | Status |
|---|---|
| GitHub repository: modular code, `requirements.txt`, sample configuration | This repository; `config/config.yaml` and `config/config_retail.yaml` are sample configs |
| Annotated demo video, 30 to 60 s | **TODO: link or path to `demo_final.mp4`**, see section 9 |
| Technical documentation (this README) | Sections 4, 5 and 6 cover the three required topics |
| Live walkthrough | Pipeline, logs and code structure are described in sections 3 and 7 |

### What the documentation must cover

| Required topic | Section |
|---|---|
| Architectural justification of the detection, tracking and pose/action models | 4 |
| Strategies to minimize ID switches during crowd occlusion and low-light conditions | 5 |
| Measured inference speed on the stated hardware, and an optimization roadmap for multi-camera real-time deployment (TensorRT, ONNX Runtime, DeepStream) | 6 |

---

## 2. Quick start

Tested with Python 3.12 on Windows with CPU-only PyTorch. The assignment asks for Python 3.9 or newer.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. put a video in input/ and check its metadata
python tools/check_env.py input/retailstore.mp4

# 2. draw zones on a representative frame (click points, n = next zone, u = undo, q = quit)
python tools/draw_zones.py input/retailstore.mp4 200 --names "Reception Counter" "Staff Area"
#    paste the printed YAML into the zones: section of your config

# 3. run the full pipeline
python -m app.main --config config/config_retail.yaml

# 4. validate the event log
python tools/summarize_events.py output/events.json

# 5. unit tests
python -m pytest tests -q
```

Notes:

- Use `opencv-python`, not `opencv-python-headless`; `draw_zones.py` needs a GUI window.
- Run from the project root, with `python -m ...` for modules and tools that import `app`.
- Model weights (`yolo11n-pose.pt`) are downloaded by Ultralytics on first use. Keep a local copy for offline use.

### Running on a new video

```powershell
python tools/check_env.py input/newvideo.mp4
python -m app.main --config config/config_retail.yaml --source input/newvideo.mp4 --auto-zones --max-frames 300
```

`--auto-zones` places two placeholder rectangles so a first annotated output appears immediately; it says
nothing about the real layout. For real analysis, redraw the zones with `tools/draw_zones.py`, copy the config,
set `video.source` and paste the zones. Zones are pixel polygons for one camera view, so each new camera needs its own.

### Outputs

| File | Content |
|---|---|
| `output/annotated_demo.mp4` | Annotated video |
| `output/events.json`, `output/events.csv` | Structured event log |
| `output/run_summary.json` | Source properties, hardware, model settings, processing FPS, per-stage latency |

---

## 3. Architecture

```
frame -> [optional CLAHE] -> YOLO11-pose + ByteTrack -> Track objects (id, box, keypoints)
      -> TrackGate (confirm after N frames)
      -> ZoneManager (foot point in polygon) -> DwellTracker (debounced state machine)
      -> BehaviorClassifier (rolling-window motion, majority vote, loiter timer)
      -> EventLogger (state changes only)  +  Annotator (overlay) -> annotated video
```

```
app/
  detection/detector.py       YOLO pose wrapper (tracking runs inside model.track)
  tracking/tracker.py         Track dataclass, Ultralytics-result adapter, TrackGate
  analytics/zone_manager.py   ray-casting point-in-polygon, overlapping zones, placeholder zones
  analytics/dwell_time.py     enter/exit debounce, grace period, cumulative dwell
  analytics/trajectory.py     EMA-smoothed fixed-length trails
  analytics/behavior.py       temporal pose/motion heuristics
  events/event_logger.py      JSON and CSV writer, schema, backfill of Unknown actions
  visualization/annotator.py  zones, boxes, trails, skeleton, HUD
  utils/                      video reader, per-stage timer, CLAHE/darken, ID-quality metrics
  pipeline.py, main.py        orchestration and command-line entry point
config/                       config files and tracker YAMLs
tools/                        check_env, draw_zones, summarize_events, standing_durations,
                              compare_trackers, lowlight_test, benchmark, pick_demo_window, cut_video
tests/                        unit tests (zones, dwell, behavior, events, metrics, overlay)
```

Everything downstream of `tracking/tracker.py` works on plain `Track` objects and does not import
Ultralytics, so the detector or tracker can be swapped without touching the zone, dwell, behavior or logging code.

---

## 4. Architectural justification: detection, tracking and pose/action models

**Detection and pose: YOLO11n-pose.** One forward pass returns person boxes and 17 keypoints, so pose-based
rules cost no second network. The nano variant was chosen because development used a CPU-only machine; it
trades accuracy on small or distant people for speed. A larger variant (the `s` size) is the natural upgrade
when a GPU is available. **TODO: add a measured nano-vs-small comparison only if you ran one.**

**Tracking: ByteTrack (default).** Its second association stage matches low-confidence detections to existing
tracks, which helps keep partly occluded people attached to their ID. It is lightweight and uses no appearance
model, so it cannot re-identify a person after a long absence. BoT-SORT (camera-motion compensation, ReID disabled)
was compared on the mall clip and gave no meaningful gain on a static camera (section 8.3), so ByteTrack stayed
the default. The tracker runs inside `model.track()`, which keeps tracker state between frames with `persist=True`.

**Pose / action recognition: temporal pose and motion heuristics, not a trained action model.**

- With no labeled action data and a 24-hour budget, explainable rules were chosen over a learned classifier
  such as SlowFast.
- Walking and Standing come from box motion normalized by box height; Loitering adds a dwell timer inside a zone.
- Keypoints currently drive the optional Hand Raised rule and the skeleton overlay.
- The consequence is that behaviors are only as good as these rules (section 12 lists the gaps).

**Zone test: foot point.** The bottom-centre of the box approximates where a person touches the floor; the box
centre can lie inside a zone while the person stands outside it.

**Time: video time only.** All timestamps and dwell values come from `frame_index / source_fps`, never from the
wall clock, so results do not depend on how fast the machine runs.

---

## 5. Strategies for ID switches, occlusion and low light

### Occlusion and ID switches

- **ByteTrack's low-confidence second pass** recovers people whose detection confidence drops while partly hidden;
  the detector confidence threshold is set low enough for those boxes to reach the tracker.
- **`track_buffer` raised above the default** and a higher new-track threshold, so lost tracks are kept longer and
  fewer spurious tracks start (`config/bytetrack_custom.yaml`).
- **`TrackGate`** withholds a track from zones, behavior and logs until it has been seen for `min_track_frames`
  frames, so one- and two-frame ghost IDs never reach the analytics.
- **Analytics tolerate short gaps:** zone visits survive missing frames through a grace period and a
  consecutive-frame debounce, so a brief tracking loss does not cut a visit in two.
- **Measured, not assumed:** `tools/compare_trackers.py` reports ID lifespans and a handover proxy
  (new IDs starting where another just ended) and lists each suspected switch with a timestamp so it can be
  checked in the video (section 8.2).
- **Not implemented:** appearance ReID, which would be the next step for long occlusions and merging groups.

### Low light

- Optional **CLAHE on the luminance channel** (`preprocess.clahe`) before inference.
- `tools/lowlight_test.py` measures detections per frame on an original, a darkened and a darkened-plus-CLAHE copy.
- Measured effect under mild simulated darkening: no benefit (section 8.4), so CLAHE is off by default and
  **no low-light robustness is claimed.**
- Further options, not implemented: tuning the confidence threshold for dim footage and testing on real low-light
  sensor video.

---

## 6. Measured speed and optimization roadmap

### 6.1 Measured speed

Hardware: CPU only, **TODO: CPU model name, RAM, and power mode**. All numbers below were measured with
`tools/benchmark.py` or the pipeline's own `run_summary.json`.

**Retail clip, single full-pipeline run** (overlay and video writing included; 1270x720 at 13.09 FPS source):

| Stage | ms per frame | share |
|---|---|---|
| Pose, detection and tracking | 75.52 | 88% |
| Analytics (gate, zones, dwell, behavior, logging) | 0.28 | under 1% |
| Overlay and video write | 9.80 | 11% |
| **Sum of stages** | **85.60** | |

Processing speed was 11.2 FPS against a 13.09 FPS source, about 86% of real time.


Median 15.4 FPS (min 11.8, max 19.0), about 62% of the 25 FPS source. Run-to-run variation on this laptop was
large. **TODO: add a retail 3-run benchmark with
`python -m tools.benchmark --config config/config_retail.yaml --frames 500 --runs 3`.** Frame decoding is not timed
inside a stage, so 1000 / FPS is slightly larger than the sum of stages.

**Takeaway:** inference dominates frame time and the whole analytics layer is negligible, so speed work belongs in
the model and in rendering, not in the zone or behavior code.

### 6.2 Optimization roadmap for multi-camera real-time deployment

These are plans. None has been measured unless stated.

1. **GPU inference with FP16.** The pose model is the dominant cost (80 to 88% of frame time), so this is the first step.
2. **ONNX Runtime.** Export with `yolo export model=yolo11n-pose.pt format=onnx` and run through ONNX Runtime for a
   portable, optimized graph. **TODO: add measured ONNX numbers only if you ran them; otherwise leave it as a plan.**
3. **TensorRT.** Build FP16 engines, then INT8 with calibration data from the target cameras, validating accuracy after each step.
4. **Batch across cameras.** Gather frames from several streams into one inference call, keeping an independent tracker,
   zone set and behavior state per camera.
5. **Decouple the stages.** Run decode, inference, tracking and rendering in separate workers or processes with bounded
   queues, and render overlays only on demand or at reduced resolution (10 to 20% of frame time here).
6. **NVIDIA DeepStream.** Hardware decode, batched inference and tracking in one multi-stream pipeline, with
   synchronized timestamps across cameras.
7. **Later work:** cross-camera ReID and camera calibration or a ground-plane homography for consistent zones.

---

## 7. How the analytics work

### Zones and dwell time

- **Point in polygon:** ray casting. A ray from the foot point crosses polygon edges; an odd count means inside.
  It handles concave polygons, and points exactly on an edge count as inside. Zones may overlap.
- **Debounced state machine** per (track, zone): inside after `enter_frames` consecutive inside frames, outside after
  `exit_frames` consecutive outside frames. A track missing longer than `track_loss_grace_sec` closes its visit.
- **Timing rules:** a visit starts at the first frame of the confirming streak and ends at the last frame the person was
  seen inside, so debounce delay never inflates dwell. Frames where a track is briefly missing neither count in nor out.
- **Cumulative dwell** is the sum of closed visits plus the open visit, per track and zone, shown live above each person.
- **Trails:** a fixed-length history of box centres, smoothed with an exponential moving average and drawn with fading.

### Behavior labels

- **Speed:** net foot-point displacement over a rolling window, divided by mean box height (body heights per second),
  so one threshold serves near and far people.
- **Walking / Standing:** speed above or below the threshold, then a majority vote over recent frames. A label needs
  `behavior_min_votes` votes to appear, and ties keep the previous label.
- **Loitering:** smoothed Standing inside a zone, continuously, for `loitering_threshold_sec`. Leaving the zone or
  walking resets the timer.
- **Hand Raised (disabled by default):** wrist above shoulder, both keypoints confident, for N consecutive frames.
  Unit-tested but not validated on real footage.
- **Unknown:** too little history or a box smaller than `min_bbox_height_px`. Unknown is never logged.

### Event log schema

The five required fields keep the assignment's format. `action` is always a behavior label; zone entry and exit are
carried in the extra `event_type` field, as is `confidence`.

```json
{
  "timestamp": "00:01:02.48",
  "track_id": 45,
  "zone": "Zone B - Staff Area",
  "action": "Loitering",
  "dwell_time_sec": 22.2,
  "event_type": "loitering_start",
  "confidence": 0.8
}
```

(Format illustration; the confidence value shown is illustrative.)

`event_type` is one of `zone_enter`, `zone_exit`, `action_change`, `loitering_start`. Events are logged on state changes
only and sorted by video time. A zone event that fires before a person has a behavior label carries that person's next
label if it arrives within 3 s, and `Unknown` otherwise. `zone` is `null` when the person is outside every zone.

---

## 8. Results on the retail clip

Source: 1270x720 at 13.09 FPS, 1452 frames (about 110.9 s), CPU only.

### 8.1 Behavior and zone results

| Measure | First retail run (initial zones and settings) | Final run |
|---|---|---|
| Confirmed IDs | 64 | **TODO** |
| Events logged | 264 (151 action changes, 56 zone enters, 56 zone exits, 1 loitering start) | **TODO** |
| Behavior changes | 87 Standing, 64 Walking, 1 Loitering | **TODO** |
| Complete zone visits | 56 | 50 |
| Zone A (Reception Counter) | 47 visits by 25 people, max cumulative dwell 28.3 s | **TODO** |
| Zone B (Staff Area) | 9 visits by 7 people, max cumulative dwell 70.6 s | **TODO** |
| Loitering at the 15 s default | 1 event: ID 45, Staff Area, 00:01:02.48, dwell 22.2 s | **TODO** |
| Log validation | `VALIDATION: OK` | **TODO** |

Fill the final-run column from `python tools/summarize_events.py output/events.json` and `output/run_summary.json`.
**TODO: describe what changed between the two runs** (zones redrawn, `enter_frames` / `exit_frames`, trail length).

### 8.2 Tracking quality (proxy metrics, no ground truth)

There is no ground-truth annotation, so these are **proxies and not IDF1 or MOTA**. "Short" means an ID that lived
under 1 s; "long" means 3 s or more. The handover proxy counts new IDs that start close in space and time to where
another ID just ended, which probably indicates an ID switch but also matches ordinary entries and exits near the
frame edge.

**Retail clip, ByteTrack, full clip:**

| Frames | IDs | short | long | median life | handover proxy | FPS (detection and tracking only) |
|---|---|---|---|---|---|---|
| 1452 | 69 | 9 | 45 | 4.81 s | 17 | 19.5 |

**TODO:** the head count of distinct people in the clip, and how many suspected interior switches you checked against
the video and how many were real ID switches.

### 8.3 Tracker tuning and comparison (mall clip, first 500 frames)

| Configuration | IDs | short | long | Note |
|---|---|---|---|---|
| Baseline (confidence 0.25, new-track 0.25, buffer 60) | 34 | 18 | 9 | many ghost IDs |
| Tuned ByteTrack (**TODO: exact values from your config**) | 19 | 3 | 9 | 15 fewer short IDs, no long tracks lost |

| Tracker | FPS | IDs | short | long | median life | handover proxy |
|---|---|---|---|---|---|---|
| ByteTrack | 16.2 | 18 | 3 | 9 | 2.68 s | 2 |
| BoT-SORT (motion compensation, no ReID) | 12.8 | 18 | 4 | 10 | 3.14 s | 2 |

The two were equivalent on these proxies for a static camera, and ByteTrack was about 21% faster. Each figure is
from a single run.

### 8.4 Low-light test (simulated, mall clip)

Detections per frame over 100 sampled frames, darkened with gamma 2.0 and gain 0.6:

| Variant | detections per frame |
|---|---|
| Original | 4.90 |
| Darkened | 4.69 |
| Darkened + CLAHE | 4.70 |

Mild simulated darkening reduced detections by about 4%, and CLAHE gave no measurable recovery. These are raw detection
counts without ground truth, and synthetic darkening lacks real sensor noise, so this does not demonstrate robustness in
true low light. **TODO: add the harsher run (gamma 3.0, gain 0.3) if you ran it.**

---

## 9. Demo video

`output/demo_final.mp4` is a 55 s segment of the annotated run, chosen with `tools/pick_demo_window.py`, which ranks
windows by whether the log contains a loitering event, complete zone visits with dwell time, both zones and behavior variety.

```powershell
python tools/pick_demo_window.py output/events.json --window 50
ffmpeg -y -ss 32 -i output\annotated_demo.mp4 -t 55 -vcodec libx264 -crf 26 -preset medium -pix_fmt yuv420p output\demo_final.mp4
# without ffmpeg:
python tools/cut_video.py output/annotated_demo.mp4 output/demo_final.mp4 --start 32 --duration 55
```

The on-screen clock keeps the original video time, so it matches the `timestamp` values in `events.json`.

**TODO: after watching the final cut, confirm and list the timestamps of:** a Loitering label on screen, one zone
entry with the dwell timer counting and the matching exit, clearly visible trails, stable IDs, and the FPS panel.
Link: **TODO**.

---

## 10. Configuration reference

Config files live in `config/`. Frame-count settings assume the source frame rate; the retail clip runs at 13.09 FPS, so
one frame lasts about 76 ms there versus 40 ms at 25 FPS.

| Key | Default | Meaning |
|---|---|---|
| `video.source` / `video.output` | | Input video and annotated output paths |
| `video.frame_limit` | 0 | 0 processes the whole clip |
| `model.weights` | `yolo11n-pose.pt` | Pose model |
| `model.tracker` | `config/bytetrack_custom.yaml` | Tracker settings (`track_buffer`, thresholds) |
| `model.confidence`, `model.imgsz`, `model.device` | **TODO: your tuned values** | Detection threshold, inference size, `auto` picks CUDA if present |
| `preprocess.clahe` | false | CLAHE on the luminance channel before inference |
| `overlay.skeleton` | false | Draw pose keypoints and limbs (joints below the confidence threshold are skipped) |
| `analytics.enter_frames` / `exit_frames` | 3 / 8 | Consecutive frames needed to enter or leave a zone (**TODO: values used in the final run**) |
| `analytics.track_loss_grace_sec` | 1.0 | A track missing longer than this closes its open zone visits |
| `analytics.min_track_frames` | 10 | Track confirmation gate |
| `analytics.behavior_window_sec` | 1.5 | Motion window for speed |
| `analytics.walk_speed_bbox_per_sec` | 0.25 | Walking threshold in body heights per second (**TODO: tuned value and how you chose it**) |
| `analytics.behavior_smooth_frames` / `behavior_min_votes` | 15 / 5 | Majority-vote window and minimum votes before a label appears |
| `analytics.loitering_threshold_sec` | 15 | Continuous standing inside a zone before Loitering |
| `analytics.min_bbox_height_px` | 40 | Smaller boxes yield Unknown |
| `analytics.hand_raise_enabled` / `hand_raise_frames` | false / 8 | Optional hand-raise rule |
| `analytics.trajectory_length` | 30 | Trail length in points (**TODO: value used for the demo**) |
| `analytics.debug` | false | Show measured speed above each person for tuning |
| `zones` | | List of `name` and `polygon` (pixel coordinates) |

---

## 11. Testing and validation

`python -m pytest tests -q` runs the unit-test suite, which covers:

- point-in-polygon, including boundary, concave and overlapping zones, and the placeholder zones;
- the dwell state machine: debounce, flicker, repeat visits, track loss and grace, finalize;
- behavior smoothing, minimum votes, tie-breaking, loitering and the optional hand raise;
- the track gate, event schema and types, timestamp format, Unknown backfill, the ID metrics and the overlay.

The tests use synthetic coordinates and timestamps, so they need no video or model. **TODO: add the pass count from your
own `pytest` run.** `tools/summarize_events.py` validates a real log (required fields and types, timestamp format, ordering,
enter/exit pairing, non-negative dwell) and prints per-zone visit statistics and loitering events.

---

## 12. Known limitations

- ByteTrack has no appearance model: long occlusions and merging groups can swap or fragment IDs. Tracking quality was
  measured with proxy metrics only, not ground-truth IDF1.
- Behaviors are heuristics. There is **no Sitting rule**, so a seated person is labelled Standing. Hand Raised is
  implemented and unit-tested but disabled and not validated on this footage. The walking threshold is scene-dependent.
- The foot point assumes the bottom of the box is near the feet. People cut off by the frame edge or hidden behind a counter
  have a shifted foot point, so a zone may need to extend beyond the floor area.
- Zones are pixel polygons for one camera view. There is no lens-distortion correction or ground-plane homography.
- Frame-count settings (`enter_frames`, `exit_frames`, smoothing) depend on the source frame rate; the retail clip runs at 13.09 FPS.
- CPU-only operation ran at about 86% of real time on the retail clip and 62% on the 25 FPS mall clip.
- The footage is a retail-store proxy, not a casino. Thresholds tuned here may not transfer.

---

## 13. Reproducing the reported results

| Result | Command |
|---|---|
| Full retail run, event log, summary | `python -m app.main --config config/config_retail.yaml` |
| Log validation and zone statistics | `python tools/summarize_events.py output/events.json` |
| Tracker proxies and suspected ID switches | `python -m tools.compare_trackers --config config/config_retail.yaml --frames 0 --trackers config/bytetrack_custom.yaml` |
| Tracker comparison | `python -m tools.compare_trackers --frames 500 --trackers config/bytetrack_custom.yaml config/botsort_custom.yaml` |
| Speed benchmark (median of 3) | `python -m tools.benchmark --frames 500 --runs 3` |
| Low-light test | `python -m tools.lowlight_test --frames 500 --step 5` |
| Demo window ranking and cut | `python tools/pick_demo_window.py output/events.json --window 50`, then `tools/cut_video.py` or ffmpeg |

---

## 14. Dataset attribution and license

**TODO: dataset or video name, authors, source URL, license and citation for the retail clip, and for the mall clip if it
is mentioned.** Do not redistribute the raw videos unless their licenses allow it. Model weights are downloaded by
Ultralytics on first run and are not committed.
