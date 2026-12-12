"""Debounced zone state machine + cumulative dwell, driven only by VIDEO time.

Per (track, zone):
  OUTSIDE --(enter_frames consecutive frames inside)--> INSIDE   [emit 'zone_enter']
  INSIDE  --(exit_frames consecutive frames outside)--> OUTSIDE  [emit 'zone_exit']
  INSIDE  --(track missing longer than grace)--------> OUTSIDE   [emit 'zone_exit']

Timing rules:
  * a visit starts at the FIRST frame of the confirming streak (not the confirming frame);
  * a visit ends at the LAST frame the person was seen inside (not when we noticed),
    so debounce delay never inflates dwell time;
  * frames where the track is briefly missing neither count in nor out (state is held).
"""
from dataclasses import dataclass
from typing import Dict, List, Set


@dataclass
class ZoneEvent:
    kind: str          # 'zone_enter' | 'zone_exit'
    track_id: int
    zone: str
    t_sec: float
    dwell_sec: float   # cumulative dwell in this zone after the event


class _State:
    __slots__ = ("inside", "in_count", "out_count", "cand_start",
                 "visit_start", "last_inside_t", "closed")

    def __init__(self):
        self.inside = False
        self.in_count = 0
        self.out_count = 0
        self.cand_start = 0.0
        self.visit_start = 0.0
        self.last_inside_t = 0.0
        self.closed = 0.0          # dwell from completed visits


class DwellTracker:
    def __init__(self, zone_names: List[str], enter_frames: int = 3,
                 exit_frames: int = 8, grace_sec: float = 1.0):
        self.zone_names = list(zone_names)
        self.enter_frames = max(1, enter_frames)
        self.exit_frames = max(1, exit_frames)
        self.grace_sec = grace_sec
        self._states: Dict[tuple, _State] = {}
        self._last_seen: Dict[int, float] = {}

    # ---------- core update ----------
    def update(self, t_sec: float, present: Dict[int, Set[str]]) -> List[ZoneEvent]:
        """present: {track_id: set of zone names containing the foot point} for this frame."""
        events: List[ZoneEvent] = []

        for tid, zones_in in present.items():
            self._last_seen[tid] = t_sec
            for zone in self.zone_names:
                inside_now = zone in zones_in
                st = self._states.get((tid, zone))
                if st is None:
                    if not inside_now:
                        continue
                    st = self._states[(tid, zone)] = _State()

                if st.inside:
                    if inside_now:
                        st.out_count = 0
                        st.last_inside_t = t_sec
                    else:
                        st.out_count += 1
                        if st.out_count >= self.exit_frames:
                            events.append(self._close(tid, zone, st, "zone_exit"))
                else:
                    if inside_now:
                        if st.in_count == 0:
                            st.cand_start = t_sec
                        st.in_count += 1
                        if st.in_count >= self.enter_frames:
                            st.inside = True
                            st.visit_start = st.cand_start
                            st.last_inside_t = t_sec
                            st.out_count = 0
                            st.in_count = 0
                            events.append(ZoneEvent("zone_enter", tid, zone, st.visit_start, st.closed))
                    else:
                        st.in_count = 0          # flicker: streak broken

        # tracks that vanished longer than the grace period
        for tid in list(self._last_seen):
            if tid in present:
                continue
            if t_sec - self._last_seen[tid] > self.grace_sec:
                for zone in self.zone_names:
                    st = self._states.get((tid, zone))
                    if st is None:
                        continue
                    if st.inside:
                        events.append(self._close(tid, zone, st, "zone_exit"))
                    st.in_count = 0
                del self._last_seen[tid]
        return events

    def _close(self, tid: int, zone: str, st: _State, kind: str) -> ZoneEvent:
        st.closed += max(0.0, st.last_inside_t - st.visit_start)
        st.inside = False
        st.out_count = 0
        st.in_count = 0
        return ZoneEvent(kind, tid, zone, st.last_inside_t, st.closed)

    def finalize(self) -> List[ZoneEvent]:
        """Call at end of video: close every open visit at its last-seen-inside time."""
        events = []
        for (tid, zone), st in self._states.items():
            if st.inside:
                events.append(self._close(tid, zone, st, "zone_exit"))
        return events

    # ---------- queries ----------
    def dwell(self, tid: int, zone: str, t_sec: float) -> float:
        """Cumulative dwell (closed visits + current open visit) at video time t_sec."""
        st = self._states.get((tid, zone))
        if st is None:
            return 0.0
        d = st.closed
        if st.inside:
            d += max(0.0, t_sec - st.visit_start)
        return d

    def zones_inside(self, tid: int) -> List[str]:
        return [z for z in self.zone_names
                if (st := self._states.get((tid, z))) is not None and st.inside]
