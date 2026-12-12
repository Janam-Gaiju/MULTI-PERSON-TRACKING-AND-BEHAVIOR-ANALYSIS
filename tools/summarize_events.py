"""Validate and summarize an events.json produced by the pipeline.
Usage: python tools/summarize_events.py [output/events.json]
Checks: required fields/types, timestamp format, time ordering, enter/exit pairing,
non-negative dwell. Prints per-zone visit statistics (churn indicators) and loitering events.
"""
import json
import re
import statistics
import sys
from collections import Counter, defaultdict

REQUIRED = ["timestamp", "track_id", "zone", "action", "dwell_time_sec"]
TS = re.compile(r"^\d{2}:\d{2}:\d{2}\.\d{2}$")


def to_sec(ts):
    h, m, s = ts.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "output/events.json"
    recs = json.load(open(path, encoding="utf-8"))
    problems = []

    for i, r in enumerate(recs):
        for k in REQUIRED:
            if k not in r:
                problems.append(f"#{i}: missing field '{k}'")
        if not TS.match(str(r.get("timestamp", ""))):
            problems.append(f"#{i}: bad timestamp {r.get('timestamp')!r}")
        if not isinstance(r.get("track_id"), int):
            problems.append(f"#{i}: track_id not int")
        if not isinstance(r.get("dwell_time_sec"), (int, float)) or r.get("dwell_time_sec", 0) < 0:
            problems.append(f"#{i}: bad dwell_time_sec {r.get('dwell_time_sec')!r}")

    times = [to_sec(r["timestamp"]) for r in recs if TS.match(str(r.get("timestamp", "")))]
    if times != sorted(times):
        problems.append("records are not sorted by timestamp")

    # enter/exit must alternate per (track, zone); also collect per-visit lengths
    state, enter_t = {}, {}
    visits = defaultdict(list)                       # zone -> [(track_id, length_sec)]
    for r in recs:
        et = r.get("event_type")
        key = (r["track_id"], r["zone"])
        if et == "zone_enter":
            if state.get(key):
                problems.append(f"double zone_enter for ID {key[0]} in {key[1]} at {r['timestamp']}")
            state[key] = True
            enter_t[key] = to_sec(r["timestamp"])
        elif et == "zone_exit":
            if not state.get(key):
                problems.append(f"zone_exit without enter for ID {key[0]} in {key[1]} at {r['timestamp']}")
            else:
                visits[r["zone"]].append((r["track_id"], to_sec(r["timestamp"]) - enter_t[key]))
            state[key] = False
    for (tid, zone), open_ in state.items():
        if open_:
            problems.append(f"ID {tid} never exited {zone}")

    print(f"records: {len(recs)}")
    print("by event_type:", dict(Counter(r.get("event_type") for r in recs)))
    print("by action    :", dict(Counter(r["action"] for r in recs)))

    print("\nper zone (churn indicators):")
    maxd = defaultdict(float)
    for r in recs:
        if r.get("zone") and r.get("event_type") == "zone_exit":
            maxd[r["zone"]] = max(maxd[r["zone"]], r["dwell_time_sec"])
    for zone, vs in visits.items():
        lens = [l for _, l in vs]
        people = len({t for t, _ in vs})
        short = sum(1 for l in lens if l < 1.0)
        print(f"  {zone}: {len(vs)} visits, {people} people ({len(vs) / people:.1f} visits/person), "
              f"median visit {statistics.median(lens):.1f}s, visits under 1s: {short}, "
              f"max cumulative dwell {maxd[zone]:.1f}s")
    if not visits:
        print("  (no completed zone visits)")

    loiter = [r for r in recs if r.get("event_type") == "loitering_start"]
    print(f"\nloitering events: {len(loiter)}")
    for r in loiter:
        print(f"  {r['timestamp']} ID {r['track_id']} in {r['zone']} (dwell {r['dwell_time_sec']}s)")

    print("\nVALIDATION:", "OK" if not problems else f"{len(problems)} problem(s)")
    for p in problems[:20]:
        print("  -", p)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()