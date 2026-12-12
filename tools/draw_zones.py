"""Click polygon zones on a video frame; prints YAML for config.zones.
The frame is scaled to fit your screen; clicks are mapped back to real video pixels.

Usage:
  python tools/draw_zones.py input/retailstore.mp4 [frame_index] [--names "Reception Counter" "Staff Area"]

Keys:  left-click add point | n finish this zone, start next | u undo point | q quit and print
"""
import argparse

import cv2
import numpy as np


def scale_for(width: int, height: int, max_w: int = 1280, max_h: int = 720) -> float:
    """Display scale (<= 1) so the frame fits on screen."""
    return min(1.0, max_w / width, max_h / height)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("frame", nargs="?", type=int, default=0)
    ap.add_argument("--names", nargs="*", default=[])
    ap.add_argument("--max-width", type=int, default=1280)
    ap.add_argument("--max-height", type=int, default=720)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {args.video}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("Could not read that frame (index past the end of the video?)")

    h, w = frame.shape[:2]
    s = scale_for(w, h, args.max_width, args.max_height)
    base = cv2.resize(frame, (int(w * s), int(h * s))) if s < 1 else frame.copy()
    print(f"video {w}x{h}, display scale {s:.2f}")

    polys, current = [], []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append((int(round(x / s)), int(round(y / s))))     # store REAL coordinates

    def to_disp(pts):
        return np.array([(int(x * s), int(y * s)) for x, y in pts], dtype=np.int32)

    cv2.namedWindow("draw_zones", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("draw_zones", on_mouse)
    while True:
        img = base.copy()
        for p in polys:
            cv2.polylines(img, [to_disp(p)], True, (0, 255, 0), 2)
        for pt in to_disp(current):
            cv2.circle(img, tuple(int(v) for v in pt), 4, (0, 0, 255), -1)
        if len(current) > 1:
            cv2.polylines(img, [to_disp(current)], False, (0, 165, 255), 2)
        zone_no = len(polys) + 1
        label = args.names[zone_no - 1] if zone_no <= len(args.names) else ""
        cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(img, f"Drawing Zone {chr(64 + zone_no)} {label} | click points, n=finish zone, u=undo, q=quit",
                    (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        cv2.imshow("draw_zones", img)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("n") and len(current) >= 3:
            polys.append(current.copy()); current.clear()
        elif k == ord("u") and current:
            current.pop()
        elif k == ord("q"):
            break
    cv2.destroyAllWindows()
    if len(current) >= 3:
        polys.append(current)

    print("\nPaste this under zones: in your config (then rename if needed):\nzones:")
    for i, p in enumerate(polys):
        extra = f" - {args.names[i]}" if i < len(args.names) else ""
        print(f'  - name: "Zone {chr(65 + i)}{extra}"')
        print(f"    polygon: {[list(pt) for pt in p]}")


if __name__ == "__main__":
    main()
