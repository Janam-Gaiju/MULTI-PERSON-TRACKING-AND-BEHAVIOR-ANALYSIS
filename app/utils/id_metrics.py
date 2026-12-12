"""Ground-truth-free tracking-quality proxies.
These are NOT IDF1/MOTA. They compare trackers on the same clip:
  * lifespan stats: many very short IDs = ghosts / fragmentation
  * handover proxy: a new ID starting near where another ID ended within a short time
    is probably the same person after an ID switch.
"""
import math
import statistics
from typing import Dict


class IDRecorder:
    def __init__(self):
        self.rec: Dict[int, dict] = {}

    def add(self, frame_idx: int, track):
        r = self.rec.get(track.track_id)
        c = track.center
        if r is None:
            self.rec[track.track_id] = {"first": frame_idx, "last": frame_idx, "count": 1,
                                        "first_xy": c, "last_xy": c, "h": track.height}
        else:
            r["last"], r["last_xy"] = frame_idx, c
            r["count"] += 1
            r["h"] = 0.9 * r["h"] + 0.1 * track.height


def lifespan_stats(rec: Dict[int, dict], fps: float) -> dict:
    counts = [r["count"] for r in rec.values()]
    return {
        "ids_total": len(rec),
        "ids_under_1s": sum(1 for c in counts if c < fps),
        "ids_3s_or_more": sum(1 for c in counts if c >= 3 * fps),
        "median_life_sec": round(statistics.median(counts) / fps, 2) if counts else 0.0,
    }


def handover_pairs(rec: Dict[int, dict], fps: float, total_frames: int,
                   max_gap_sec: float = 1.5, max_dist_heights: float = 1.0,
                   frame_wh=None, edge_frac: float = 0.05) -> list:
    """List suspected ID switches: a new ID starting close (space and time) to where an older ID ended.
    near_edge=True marks pairs touching the frame border, which are often people leaving/entering
    (not switches), so judge 'interior' pairs first."""
    def near_edge(xy):
        if not frame_wh:
            return False
        w, h = frame_wh
        x, y = xy
        return x < edge_frac * w or x > (1 - edge_frac) * w or y < edge_frac * h or y > (1 - edge_frac) * h

    used, pairs = set(), []
    ended = [(tid, r) for tid, r in rec.items() if r["last"] < total_frames - 1]
    for bid, b in sorted(rec.items(), key=lambda kv: kv[1]["first"]):
        best, best_d = None, None
        for aid, a in ended:
            if aid == bid or aid in used:
                continue
            gap = b["first"] - a["last"]
            if not (0 < gap <= max_gap_sec * fps):
                continue
            d = math.hypot(a["last_xy"][0] - b["first_xy"][0], a["last_xy"][1] - b["first_xy"][1])
            if d <= max_dist_heights * a["h"] and (best_d is None or d < best_d):
                best, best_d = aid, d
        if best is not None:
            used.add(best)
            a = rec[best]
            pairs.append({
                "old_id": best, "new_id": bid,
                "t_end_sec": round(a["last"] / fps, 2), "t_start_sec": round(b["first"] / fps, 2),
                "gap_sec": round((b["first"] - a["last"]) / fps, 2), "dist_px": round(best_d, 1),
                "x": round(a["last_xy"][0]), "y": round(a["last_xy"][1]),
                "near_edge": near_edge(a["last_xy"]) or near_edge(b["first_xy"]),
            })
    return pairs


def handover_proxy(rec: Dict[int, dict], fps: float, total_frames: int,
                   max_gap_sec: float = 1.5, max_dist_heights: float = 1.0) -> int:
    """Count of suspected ID switches (see handover_pairs)."""
    return len(handover_pairs(rec, fps, total_frames, max_gap_sec, max_dist_heights))
