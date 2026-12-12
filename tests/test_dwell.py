from app.analytics.dwell_time import DwellTracker

DT = 0.1  # 10 FPS test clock


def run(tracker, seq, start=0.0, tid=1, zone="A"):
    """seq: list of bools (inside?) or None (track missing). Returns (events, next_t)."""
    ev, t = [], start
    for s in seq:
        present = {} if s is None else {tid: ({zone} if s else set())}
        ev += tracker.update(round(t, 3), present)
        t += DT
    return ev, t


def mk(**kw):
    return DwellTracker(["A"], **{"enter_frames": 3, "exit_frames": 3, "grace_sec": 0.5, **kw})


def test_enter_needs_consecutive_frames():
    ev, _ = run(mk(), [True, True])
    assert ev == []
    ev, _ = run(mk(), [True, True, True])
    assert [e.kind for e in ev] == ["zone_enter"]
    assert ev[0].t_sec == 0.0            # visit starts at first frame of the streak


def test_flicker_produces_no_events():
    ev, _ = run(mk(), [True, False] * 10)
    assert ev == []


def test_exit_after_debounce_and_dwell_uses_last_inside_time():
    tr = mk()
    ev, _ = run(tr, [True] * 11 + [False] * 3)      # inside t=0.0..1.0, out from 1.1
    kinds = [e.kind for e in ev]
    assert kinds == ["zone_enter", "zone_exit"]
    assert abs(ev[1].dwell_sec - 1.0) < 1e-6        # not inflated by the 3 debounce frames


def test_repeat_visits_accumulate():
    tr = mk()
    ev1, t = run(tr, [True] * 6 + [False] * 3)       # 0.5 s visit
    ev2, t = run(tr, [True] * 6 + [False] * 3, start=t)  # another 0.5 s visit
    assert abs(ev2[-1].dwell_sec - 1.0) < 1e-6


def test_brief_loss_within_grace_keeps_visit_open():
    tr = mk()
    ev, _ = run(tr, [True] * 5 + [None] * 3 + [True] * 5)   # 0.3 s gap < 0.5 s grace
    assert [e.kind for e in ev] == ["zone_enter"]


def test_long_loss_closes_visit_at_last_seen():
    tr = mk()
    ev, _ = run(tr, [True] * 6 + [None] * 10)        # last inside at t=0.5, gap 1.0 s > grace
    assert [e.kind for e in ev] == ["zone_enter", "zone_exit"]
    assert abs(ev[1].t_sec - 0.5) < 1e-6
    assert abs(ev[1].dwell_sec - 0.5) < 1e-6


def test_live_dwell_includes_open_visit():
    tr = mk()
    run(tr, [True] * 11)                              # open visit since t=0.0
    assert abs(tr.dwell(1, "A", 1.0) - 1.0) < 1e-6
    assert tr.zones_inside(1) == ["A"]


def test_finalize_closes_open_visit():
    tr = mk()
    run(tr, [True] * 6)
    ev = tr.finalize()
    assert len(ev) == 1 and ev[0].kind == "zone_exit"
    assert abs(ev[0].dwell_sec - 0.5) < 1e-6


def test_no_duplicate_events_while_inside():
    ev, _ = run(mk(), [True] * 50)
    assert len(ev) == 1
