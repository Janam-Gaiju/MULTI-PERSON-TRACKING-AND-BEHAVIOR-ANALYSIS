"""Per-track trajectory trails: fixed-length history with EMA smoothing."""
from collections import deque
from typing import Dict, List, Tuple


class TrajectoryStore:
    def __init__(self, max_len: int = 30, alpha: float = 0.5, ttl_frames: int = 60):
        self.max_len = max_len
        self.alpha = alpha                  # EMA weight of the new point
        self.ttl_frames = ttl_frames        # drop trails of tracks unseen this long
        self._pts: Dict[int, deque] = {}
        self._last: Dict[int, int] = {}

    def add(self, tid: int, point: Tuple[float, float], frame_idx: int):
        dq = self._pts.setdefault(tid, deque(maxlen=self.max_len))
        if dq:
            px, py = dq[-1]
            point = (self.alpha * point[0] + (1 - self.alpha) * px,
                     self.alpha * point[1] + (1 - self.alpha) * py)
        dq.append(point)
        self._last[tid] = frame_idx

    def get(self, tid: int) -> List[Tuple[float, float]]:
        return list(self._pts.get(tid, []))

    def prune(self, frame_idx: int):
        for tid in [t for t, f in self._last.items() if frame_idx - f > self.ttl_frames]:
            self._pts.pop(tid, None)
            self._last.pop(tid, None)
