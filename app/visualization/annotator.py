"""Drawing helpers: zones, tracks, fading trails, behavior colors, HUD."""
import cv2
import numpy as np

PALETTE = [(255, 160, 0), (0, 200, 255), (0, 220, 120), (200, 80, 255)]

LABEL_COLORS = {
    "Walking": (0, 220, 0),
    "Standing": (0, 200, 255),
    "Loitering": (0, 0, 255),
    "Hand Raised": (255, 0, 255),
    "Unknown": (160, 160, 160),
}


def zone_color(i: int):
    return PALETTE[i % len(PALETTE)]


def label_color(label: str):
    return LABEL_COLORS.get(label, (0, 255, 0))


def draw_zones(frame, zone_manager):
    overlay = frame.copy()
    for i, z in enumerate(zone_manager.zones):
        cv2.fillPoly(overlay, [np.array(z.polygon, dtype=np.int32)], zone_color(i))
    cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)
    for i, z in enumerate(zone_manager.zones):
        pts = np.array(z.polygon, dtype=np.int32)
        cv2.polylines(frame, [pts], True, zone_color(i), 2)
        x, y = pts[0]
        cv2.putText(frame, z.name, (int(x) + 4, int(y) + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, zone_color(i), 2)


def draw_track(frame, track, lines, color=(0, 255, 0)):
    x1, y1, x2, y2 = map(int, track.bbox)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    y = max(15, y1 - 6)
    for text in reversed(lines):
        cv2.putText(frame, text, (x1, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        y -= 18


def draw_trail(frame, pts, color=(0, 255, 255)):
    n = len(pts)
    for i in range(1, n):
        a = (int(pts[i - 1][0]), int(pts[i - 1][1]))
        b = (int(pts[i][0]), int(pts[i][1]))
        k = i / n
        cv2.line(frame, a, b, tuple(int(c * (0.3 + 0.7 * k)) for c in color), max(1, int(3 * k)))


def draw_hud(frame, lines):
    """Top-left info panel on a dark strip so it stays readable on any background."""
    if isinstance(lines, str):
        lines = [lines]
    h = 12 + 24 * len(lines)
    strip = frame[0:h, 0:min(frame.shape[1], 620)]
    strip[:] = (strip * 0.35).astype(strip.dtype)
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (10, 24 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 2)


# COCO-17 skeleton edges
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]


def draw_skeleton(frame, track, min_conf: float = 0.5, color=(255, 255, 255)):
    """Draw pose keypoints and limbs; joints below min_conf are skipped (no guessing)."""
    if track.kpts is None or track.kpt_conf is None:
        return
    k, c = track.kpts, track.kpt_conf
    for a, b in SKELETON:
        if c[a] >= min_conf and c[b] >= min_conf:
            cv2.line(frame, (int(k[a][0]), int(k[a][1])), (int(k[b][0]), int(k[b][1])), color, 2)
    for i in range(len(k)):
        if c[i] >= min_conf:
            cv2.circle(frame, (int(k[i][0]), int(k[i][1])), 3, (0, 0, 255), -1)
