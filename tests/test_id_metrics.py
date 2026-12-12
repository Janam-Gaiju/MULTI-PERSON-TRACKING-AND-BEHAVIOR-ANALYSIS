import numpy as np

from app.tracking.tracker import Track
from app.utils.id_metrics import IDRecorder, handover_proxy, lifespan_stats
from app.utils.preprocess import apply_clahe, darken


def trk(tid, x, y=200.0, h=100.0):
    return Track(tid, (x - 20, y - h / 2, x + 20, y + h / 2), 0.9)


def test_lifespan_stats():
    r = IDRecorder()
    for f in range(100):
        r.add(f, trk(1, 50))
    for f in range(5):
        r.add(f, trk(2, 300))
    s = lifespan_stats(r.rec, fps=25)
    assert s["ids_total"] == 2 and s["ids_under_1s"] == 1 and s["ids_3s_or_more"] == 1


def test_handover_detected_when_new_id_starts_where_old_ended():
    r = IDRecorder()
    for f in range(0, 50):
        r.add(f, trk(1, 100))                    # ID 1 ends at frame 49
    for f in range(55, 120):
        r.add(f, trk(2, 110))                    # ID 2 starts 6 frames later, 10 px away
    for f in range(0, 120):
        r.add(f, trk(3, 700))                    # unrelated person lasting whole clip
    assert handover_proxy(r.rec, fps=25, total_frames=120) == 1


def test_no_handover_when_far_apart():
    r = IDRecorder()
    for f in range(0, 50):
        r.add(f, trk(1, 100))
    for f in range(55, 120):
        r.add(f, trk(2, 900))
    assert handover_proxy(r.rec, fps=25, total_frames=120) == 0


def test_darken_and_clahe_change_brightness():
    img = np.random.RandomState(0).randint(60, 200, (64, 64, 3), dtype=np.uint8)
    dark = darken(img)
    assert dark.mean() < img.mean() * 0.6
    out = apply_clahe(dark)
    assert out.shape == dark.shape and out.dtype == np.uint8


def test_handover_pairs_flags_edge_cases():
    from app.utils.id_metrics import handover_pairs
    r = IDRecorder()
    for f in range(0, 50):
        r.add(f, trk(1, 100))                 # interior pair
    for f in range(55, 120):
        r.add(f, trk(2, 110))
    for f in range(0, 50):
        r.add(f, trk(3, 10, y=200.0))         # ends at the left border (x=10 of width 1000)
    for f in range(55, 120):
        r.add(f, trk(4, 15, y=200.0))
    r.add(0, trk(9, 700)); [r.add(f, trk(9, 700)) for f in range(1, 120)]   # long-lived bystander
    pairs = handover_pairs(r.rec, fps=25, total_frames=120, frame_wh=(1000, 600))
    flags = {(p["old_id"], p["new_id"]): p["near_edge"] for p in pairs}
    assert flags[(1, 2)] is False and flags[(3, 4)] is True
