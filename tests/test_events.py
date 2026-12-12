import csv
import json
from types import SimpleNamespace

from app.events.event_logger import FIELDS, EventLogger
from app.utils.timing import StageTimer

REQUIRED = {"timestamp", "track_id", "zone", "action", "dwell_time_sec"}


def make(tmp_path):
    return EventLogger(str(tmp_path / "e.json"), str(tmp_path / "e.csv"))


def test_schema_types_and_timestamp(tmp_path):
    lg = make(tmp_path)
    lg.log_action(74.5, 12, "Standing", "Zone A - Gaming Table", 18.44, 0.9)
    assert lg.close() == 1
    rec = json.load(open(tmp_path / "e.json"))[0]
    assert REQUIRED <= set(rec)
    assert rec["timestamp"] == "00:01:14.50"
    assert isinstance(rec["track_id"], int) and isinstance(rec["dwell_time_sec"], float)
    assert rec["dwell_time_sec"] == 18.4
    assert rec["action"] == "Standing" and rec["event_type"] == "action_change"


def test_zone_event_action_is_behavior_not_zone_enter(tmp_path):
    lg = make(tmp_path)
    lg.log_action(1.0, 5, "Walking", None, 0.0)
    lg.log_zone_event(SimpleNamespace(kind="zone_enter", track_id=5, zone="Zone B", t_sec=2.0, dwell_sec=0.0))
    lg.close()
    recs = json.load(open(tmp_path / "e.json"))
    z = [r for r in recs if r["event_type"] == "zone_enter"][0]
    assert z["action"] == "Walking" and z["zone"] == "Zone B"


def test_unknown_not_logged_and_loitering_type(tmp_path):
    lg = make(tmp_path)
    lg.log_action(1.0, 1, "Unknown", None, 0.0)
    lg.log_action(20.0, 1, "Loitering", "Zone A", 15.2)
    assert lg.close() == 1
    assert json.load(open(tmp_path / "e.json"))[0]["event_type"] == "loitering_start"


def test_sorted_by_video_time_and_csv_matches(tmp_path):
    lg = make(tmp_path)
    lg.log(9.0, 1, "Z", "Walking", 1.0, "action_change")
    lg.log(3.0, 2, None, "Standing", 0.0, "action_change")
    lg.close()
    recs = json.load(open(tmp_path / "e.json"))
    assert [r["track_id"] for r in recs] == [2, 1]
    rows = list(csv.DictReader(open(tmp_path / "e.csv")))
    assert list(rows[0].keys()) == FIELDS
    assert rows[0]["zone"] == "" and rows[1]["zone"] == "Z"


def test_stage_timer():
    t = StageTimer()
    with t.stage("a"):
        pass
    t.frame_done()
    assert "a" in t.ms_per_frame() and t.frames == 1


def test_unknown_backfilled_from_next_label_within_window(tmp_path):
    lg = make(tmp_path)
    lg.log_zone_event(SimpleNamespace(kind="zone_enter", track_id=4, zone="Z", t_sec=1.0, dwell_sec=0.0))
    lg.log_action(1.5, 4, "Walking", "Z", 0.5)
    lg.log_zone_event(SimpleNamespace(kind="zone_enter", track_id=9, zone="Z", t_sec=1.0, dwell_sec=0.0))
    lg.log_action(9.0, 9, "Standing", "Z", 8.0)            # label arrives too late (8 s)
    lg.close()
    recs = json.load(open(tmp_path / "e.json"))
    by_id = {r["track_id"]: r for r in recs if r["event_type"] == "zone_enter"}
    assert by_id[4]["action"] == "Walking"
    assert by_id[9]["action"] == "Unknown"
