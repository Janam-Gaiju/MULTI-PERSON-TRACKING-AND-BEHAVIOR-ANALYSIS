"""Adapter: Ultralytics Result -> clean Track objects used by all analytics modules."""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

# COCO keypoint indices (YOLO pose)
NOSE, L_SHOULDER, R_SHOULDER = 0, 5, 6
L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 7, 8, 9, 10
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 11, 12, 13, 14, 15, 16


@dataclass
class Track:
    track_id: int
    bbox: Tuple[float, float, float, float]      # x1, y1, x2, y2 (pixels)
    conf: float
    kpts: Optional[np.ndarray] = None            # (17, 2) pixel coords
    kpt_conf: Optional[np.ndarray] = None        # (17,)

    @property
    def foot_point(self) -> Tuple[float, float]:
        """Bottom-centre of the box: the ground-contact point used for zone tests."""
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, y2)

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def height(self) -> float:
        return max(1.0, self.bbox[3] - self.bbox[1])


def _np(x):
    """Tensor or ndarray -> ndarray."""
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


def results_to_tracks(result) -> List[Track]:
    """Convert one Ultralytics Result into Tracks. Detections without an ID are skipped
    (the tracker has not confirmed them yet)."""
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return []
    ids = _np(boxes.id).astype(int)
    xyxy = _np(boxes.xyxy)
    conf = _np(boxes.conf)

    kxy = kcf = None
    kp = getattr(result, "keypoints", None)
    if kp is not None and getattr(kp, "xy", None) is not None:
        kxy = _np(kp.xy)
        kcf = _np(kp.conf) if getattr(kp, "conf", None) is not None else None

    tracks = []
    for i, tid in enumerate(ids):
        tracks.append(Track(
            track_id=int(tid),
            bbox=tuple(float(v) for v in xyxy[i]),
            conf=float(conf[i]),
            kpts=kxy[i] if kxy is not None else None,
            kpt_conf=kcf[i] if kcf is not None else None,
        ))
    return tracks


class TrackGate:
    """Confirms a track only after it has been seen in `min_frames` frames.
    Removes one-or-two-frame ghost IDs from zone/behavior analytics and logs."""

    def __init__(self, min_frames: int = 10):
        self.min_frames = max(1, min_frames)
        self._seen = {}

    def update(self, track_ids) -> set:
        for tid in track_ids:
            self._seen[tid] = self._seen.get(tid, 0) + 1
        return {tid for tid in track_ids if self._seen[tid] >= self.min_frames}
