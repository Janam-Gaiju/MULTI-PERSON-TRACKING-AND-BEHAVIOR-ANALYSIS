"""Behavior classification: temporal pose/motion heuristics (NOT a trained action model).

Labels: Walking | Standing | Loitering | Hand Raised (optional) | Unknown

Rules
  * Speed = net foot-point displacement over a rolling window / window duration,
    divided by mean bbox height  ->  'body heights per second'. Normalising by height
    makes the threshold work for near and far people (perspective).
  * Raw label per frame: speed >= walk threshold -> Walking, else Standing.
  * Majority vote over the last N raw labels removes flicker.
  * Loitering = smoothed Standing while inside a zone, continuously, for >= loiter_sec.
  * Hand Raised (disabled by default) = wrist above shoulder, both keypoints confident,
    for N consecutive frames.
  * Unknown = too little history, or a bbox too small to measure motion reliably.
"""
import math
from collections import Counter, deque
from typing import Dict, List, Tuple

WALKING, STANDING, LOITERING, HAND_RAISED, UNKNOWN = (
    "Walking", "Standing", "Loitering", "Hand Raised", "Unknown")

L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST = 5, 6, 9, 10


class _State:
    def __init__(self, smooth_frames: int):
        self.pos = deque()                      # (t, x, y, h)
        self.raw = deque(maxlen=smooth_frames)
        self.still_start = None
        self.hand_count = 0
        self.label = UNKNOWN
        self.base = UNKNOWN
        self.speed = 0.0
        self.last_seen = 0.0


class BehaviorClassifier:
    def __init__(self, window_sec=1.5, walk_speed=0.25, loiter_sec=15.0, smooth_frames=15,
                 min_height_px=40, min_kpt_conf=0.5, hand_raise_enabled=False,
                 hand_raise_frames=8, min_history_sec=0.5, ttl_sec=3.0, min_votes=5):
        self.window_sec = window_sec
        self.walk_speed = walk_speed
        self.loiter_sec = loiter_sec
        self.smooth_frames = max(1, smooth_frames)
        self.min_height_px = min_height_px
        self.min_kpt_conf = min_kpt_conf
        self.hand_raise_enabled = hand_raise_enabled
        self.hand_raise_frames = hand_raise_frames
        self.min_history_sec = min_history_sec
        self.ttl_sec = ttl_sec
        self.min_votes = min_votes
        self._states: Dict[int, _State] = {}

    # ----- helpers -----
    @staticmethod
    def _vote(labels, min_votes: int = 1, prefer=None) -> str:
        """Majority of known labels. Needs min_votes known labels (avoids start-of-track flips);
        ties go to `prefer` (the previous label) so a 50/50 split does not flicker."""
        known = [l for l in labels if l != UNKNOWN]
        if len(known) < max(1, min_votes):
            return UNKNOWN
        counts = Counter(known)
        top = max(counts.values())
        leaders = [l for l, c in counts.items() if c == top]
        return prefer if prefer in leaders else leaders[0]

    def _raw_label(self, st: _State, track) -> str:
        if track.height < self.min_height_px:
            return UNKNOWN
        if len(st.pos) < 2 or st.pos[-1][0] - st.pos[0][0] < self.min_history_sec:
            return UNKNOWN
        t0, x0, y0, _ = st.pos[0]
        t1, x1, y1, _ = st.pos[-1]
        mean_h = sum(p[3] for p in st.pos) / len(st.pos)
        st.speed = math.hypot(x1 - x0, y1 - y0) / (t1 - t0) / max(1.0, mean_h)
        return WALKING if st.speed >= self.walk_speed else STANDING

    def _hand_up(self, track) -> bool:
        if track.kpts is None or track.kpt_conf is None:
            return False
        for sh, wr in ((L_SHOULDER, L_WRIST), (R_SHOULDER, R_WRIST)):
            if track.kpt_conf[sh] >= self.min_kpt_conf and track.kpt_conf[wr] >= self.min_kpt_conf:
                if track.kpts[wr][1] < track.kpts[sh][1] - 0.05 * track.height:   # image y grows downward
                    return True
        return False

    # ----- main API -----
    def update(self, track, t_sec: float, zones_inside: List[str]) -> Tuple[str, bool]:
        """Returns (label, changed_since_last_frame)."""
        st = self._states.setdefault(track.track_id, _State(self.smooth_frames))
        st.last_seen = t_sec

        x, y = track.foot_point
        st.pos.append((t_sec, x, y, track.height))
        while st.pos and t_sec - st.pos[0][0] > self.window_sec:
            st.pos.popleft()

        st.raw.append(self._raw_label(st, track))
        label = self._vote(st.raw, self.min_votes, st.base)
        st.base = label

        # loitering: continuous smoothed Standing inside a zone
        if label == STANDING and zones_inside:
            if st.still_start is None:
                st.still_start = t_sec
            if t_sec - st.still_start >= self.loiter_sec:
                label = LOITERING
        elif label == WALKING or not zones_inside:
            st.still_start = None               # UNKNOWN keeps the timer running

        # optional hand raise (highest priority)
        if self.hand_raise_enabled:
            st.hand_count = st.hand_count + 1 if self._hand_up(track) else 0
            if st.hand_count >= self.hand_raise_frames:
                label = HAND_RAISED

        changed = label != st.label
        st.label = label
        return label, changed

    def speed(self, tid: int) -> float:
        st = self._states.get(tid)
        return st.speed if st else 0.0

    def prune(self, t_sec: float):
        for tid in [k for k, s in self._states.items() if t_sec - s.last_seen > self.ttl_sec]:
            del self._states[tid]
