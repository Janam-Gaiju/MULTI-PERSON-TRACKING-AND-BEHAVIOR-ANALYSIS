"""Milestone 1: pose + ByteTrack on a video, with measured processing FPS.
Run: python -m app.smoke_test
Exit condition: output video shows several people with stable IDs.
"""
import time
import cv2
import torch
import yaml
from ultralytics import YOLO

def main():
    cfg = yaml.safe_load(open("config/config.yaml"))
    v, m = cfg["video"], cfg["model"]
    device = (0 if torch.cuda.is_available() else "cpu") if m["device"] == "auto" else m["device"]

    cap = cv2.VideoCapture(v["source"])
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {v['source']}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0:
        raise RuntimeError("Invalid FPS metadata")

    writer = cv2.VideoWriter("output/smoke_test.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError("Cannot create output writer (does output/ exist?)")

    model = YOLO(m["weights"])
    limit = v["frame_limit"]
    n, t0, ids_seen = 0, time.perf_counter(), set()
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (limit and n >= limit):
                break
            res = model.track(frame, persist=True, tracker=m["tracker"], classes=[0],
                              conf=m["confidence"], imgsz=m["imgsz"], device=device, verbose=False)[0]
            if res.boxes.id is not None:
                ids_seen.update(int(i) for i in res.boxes.id.tolist())
            writer.write(res.plot())
            n += 1
            if n % 50 == 0:
                print(f"{n} frames | {n / (time.perf_counter() - t0):.1f} proc FPS")
    finally:
        cap.release()
        writer.release()

    el = time.perf_counter() - t0
    print(f"\nframes: {n} | processing FPS: {n / el:.2f} | source FPS: {fps:.2f} | "
          f"device: {device} | unique IDs: {len(ids_seen)}")
    print("Saved: output/smoke_test.mp4")
    print("Reviewer check: unique IDs should be close to the number of real people. "
          "Far more means ID switches.")

if __name__ == "__main__":
    main()
