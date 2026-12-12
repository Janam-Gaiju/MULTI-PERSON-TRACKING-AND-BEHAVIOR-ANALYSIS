from collections import defaultdict

class IdReport:
    def __init__(self, fps):
        self.fps = fps
        self.first, self.last = {}, {}
        self.count = defaultdict(int)

    def update(self, frame_idx, track_ids):
        for t in track_ids:
            self.first.setdefault(t, frame_idx)
            self.last[t] = frame_idx
            self.count[t] += 1

    def print_summary(self, top=10):
        rows = sorted(
            ((self.last[t] - self.first[t] + 1) / self.fps, self.count[t], t)
            for t in self.first
        )
        long_lived = [r for r in rows if r[0] >= 1.0]
        short = [r for r in rows if r[0] < 0.5]
        print(f"total IDs: {len(rows)} | lived >=1s: {len(long_lived)} | lived <0.5s: {len(short)}")
        for dur, n, t in sorted(rows, reverse=True)[:top]:
            print(f"  id {t}: {dur:.1f}s, {n} frames, first frame {self.first[t]}")