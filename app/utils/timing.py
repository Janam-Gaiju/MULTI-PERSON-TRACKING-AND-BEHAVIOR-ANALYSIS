"""Per-stage latency measurement (feeds the README performance table)."""
import time
from collections import defaultdict
from contextlib import contextmanager


class StageTimer:
    def __init__(self):
        self._tot = defaultdict(float)
        self.frames = 0

    @contextmanager
    def stage(self, name: str):
        t = time.perf_counter()
        try:
            yield
        finally:
            self._tot[name] += time.perf_counter() - t

    def frame_done(self):
        self.frames += 1

    def ms_per_frame(self) -> dict:
        n = max(1, self.frames)
        return {k: round(v * 1000.0 / n, 2) for k, v in self._tot.items()}
