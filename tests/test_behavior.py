from types import SimpleNamespace

import numpy as np

from app.analytics.behavior import (BehaviorClassifier, HAND_RAISED, LOITERING, STANDING,
                                    UNKNOWN, WALKING)
from app.tracking.tracker import Track, TrackGate

DT = 0.1


def trk(x, y=300.0, h=100.0, kpts=None, kconf=None, tid=1):
    return Track(tid, (x - 20, y - h, x + 20, y), 0.9, kpts, kconf)


def mk(**kw):
    base = dict(window_sec=0.5, walk_speed=0.25, loiter_sec=2.0, smooth_frames=5,
                min_history_sec=0.3, min_height_px=40)
    base.update(kw)
    return BehaviorClassifier(**base)


def run(c, xs, t0=0.0, zones=None, **tk):
    out, t = [], t0
    for x in xs:
        out.append(c.update(trk(x, **tk), round(t, 3), zones or [])[0])
        t += DT
    return out, t


def test_unknown_with_little_history():
    labels, _ = run(mk(), [100])
    assert labels == [UNKNOWN]


def test_standing_and_walking():
    labels, _ = run(mk(), [100] * 15)
    assert labels[-1] == STANDING
    labels, _ = run(mk(), [100 + 5 * i for i in range(15)])   # 50 px/s, h=100 -> 0.5/s
    assert labels[-1] == WALKING


def test_small_bbox_is_unknown():
    labels, _ = run(mk(), [100 + 5 * i for i in range(15)], h=20.0)
    assert set(labels) == {UNKNOWN}


def test_vote_ignores_unknown_and_resists_flicker():
    v = BehaviorClassifier._vote
    assert v([WALKING, STANDING, WALKING, WALKING, STANDING]) == WALKING
    assert v([UNKNOWN, UNKNOWN, STANDING]) == STANDING
    assert v([UNKNOWN, UNKNOWN]) == UNKNOWN


def test_loitering_only_inside_zone_after_threshold():
    c = mk()
    labels, t = run(c, [100] * 12, zones=["A"])
    assert labels[-1] == STANDING                      # ~1 s: not yet
    labels, t = run(c, [100] * 30, t0=t, zones=["A"])
    assert labels[-1] == LOITERING                     # well past 2 s
    c2 = mk()
    labels, _ = run(c2, [100] * 45, zones=[])          # same time, outside any zone
    assert labels[-1] == STANDING


def test_walking_resets_loitering():
    c = mk()
    _, t = run(c, [100] * 40, zones=["A"])
    labels, _ = run(c, [100 + 6 * i for i in range(20)], t0=t, zones=["A"])
    assert labels[-1] == WALKING


def _kp(wrist_y, conf=1.0):
    k = np.zeros((17, 2)); kc = np.ones(17) * conf
    k[5] = (90, 250); k[6] = (110, 250)                # shoulders
    k[9] = (80, wrist_y); k[10] = (120, 290)           # wrists
    return k, kc


def test_hand_raise_requires_conf_and_persistence():
    c = mk(hand_raise_enabled=True, hand_raise_frames=3)
    k, kc = _kp(200)
    out = [c.update(trk(100, kpts=k, kconf=kc), i * DT, [])[0] for i in range(5)]
    assert out[-1] == HAND_RAISED and out[1] != HAND_RAISED
    c2 = mk(hand_raise_enabled=True, hand_raise_frames=3)
    k, kc = _kp(200, conf=0.2)
    out = [c2.update(trk(100, kpts=k, kconf=kc), i * DT, [])[0] for i in range(5)]
    assert HAND_RAISED not in out


def test_track_gate_confirms_after_n_frames():
    g = TrackGate(3)
    assert g.update([1, 2]) == set()
    assert g.update([1]) == set()
    assert g.update([1, 2]) == {1}
    assert g.update([1, 2]) == {1, 2}


def test_min_votes_blocks_early_label():
    c = mk(min_votes=5)
    labels, _ = run(c, [100] * 10)
    assert labels[6] == UNKNOWN and labels[-1] == STANDING


def test_tie_prefers_previous_label():
    v = BehaviorClassifier._vote
    assert v([WALKING, STANDING], 1, prefer=STANDING) == STANDING
    assert v([WALKING, STANDING], 1, prefer=WALKING) == WALKING
