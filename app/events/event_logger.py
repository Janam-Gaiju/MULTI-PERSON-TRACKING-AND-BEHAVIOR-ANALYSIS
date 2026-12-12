"""Structured event log. Required schema (assignment):
    timestamp "HH:MM:SS.ff", track_id int, zone str|null, action str, dwell_time_sec float
Extras (additive only): event_type, confidence.
`action` is always a BEHAVIOR label; zone enter/exit is carried in `event_type`.
Events are written once, sorted by video time, to events.json and events.csv.
"""
import csv
import json
import os
from typing import Dict, List, Optional

from app.utils.video_reader import fmt_timestamp

FIELDS = ["timestamp", "track_id", "zone", "action", "dwell_time_sec", "event_type", "confidence"]
UNKNOWN = "Unknown"


class EventLogger:
    def __init__(self, json_path: str, csv_path: str, backfill_sec: float = 3.0):
        self.json_path = json_path
        self.csv_path = csv_path
        self.backfill_sec = backfill_sec
        self._rows: List[tuple] = []          # (t_sec, seq, record)
        self.last_action: Dict[int, str] = {}

    def log(self, t_sec: float, track_id: int, zone: Optional[str], action: str,
            dwell_sec: float, event_type: str, confidence: Optional[float] = None):
        rec = {
            "timestamp": fmt_timestamp(t_sec),
            "track_id": int(track_id),
            "zone": zone,
            "action": action,
            "dwell_time_sec": round(float(dwell_sec), 1),
            "event_type": event_type,
            "confidence": None if confidence is None else round(float(confidence), 2),
        }
        self._rows.append((t_sec, len(self._rows), rec))

    def log_zone_event(self, ev, confidence: Optional[float] = None):
        """ev: ZoneEvent. Action = the person's last known behavior label."""
        self.log(ev.t_sec, ev.track_id, ev.zone, self.last_action.get(ev.track_id, UNKNOWN),
                 ev.dwell_sec, ev.kind, confidence)

    def log_action(self, t_sec: float, track_id: int, label: str, zone: Optional[str],
                   dwell_sec: float, confidence: Optional[float] = None):
        self.last_action[track_id] = label
        if label == UNKNOWN:                   # keep the log free of 'Unknown' noise
            return
        etype = "loitering_start" if label == "Loitering" else "action_change"
        self.log(t_sec, track_id, zone, label, dwell_sec, etype, confidence)

    def _backfill_unknown(self, rows):
        """Zone events fired before a person had a behavior label carry 'Unknown'.
        Replace it with that person's next real label if it arrives within backfill_sec."""
        nxt = {}                                           # track_id -> (t, action)
        for t, _, rec in reversed(rows):
            tid = rec["track_id"]
            if rec["action"] != UNKNOWN:
                nxt[tid] = (t, rec["action"])
            elif tid in nxt and nxt[tid][0] - t <= self.backfill_sec:
                rec["action"] = nxt[tid][1]

    def close(self) -> int:
        rows = sorted(self._rows, key=lambda x: (x[0], x[1]))
        self._backfill_unknown(rows)
        records = [r for _, _, r in rows]
        for p in (self.json_path, self.csv_path):
            os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for r in records:
                w.writerow({k: ("" if r[k] is None else r[k]) for k in FIELDS})
        return len(records)
