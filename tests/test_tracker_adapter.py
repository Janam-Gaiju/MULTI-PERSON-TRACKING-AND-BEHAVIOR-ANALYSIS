import numpy as np
from types import SimpleNamespace

from app.tracking.tracker import results_to_tracks
from app.utils.video_reader import fmt_timestamp


class T:  # mimics a torch tensor
    def __init__(self, a): self.a = np.array(a)
    def cpu(self): return self
    def numpy(self): return self.a


def fake_result(with_ids=True):
    boxes = SimpleNamespace(
        id=T([3, 7]) if with_ids else None,
        xyxy=T([[10, 20, 50, 120], [200, 40, 260, 180]]),
        conf=T([0.9, 0.6]),
    )
    kp = SimpleNamespace(xy=T(np.zeros((2, 17, 2))), conf=T(np.ones((2, 17))))
    return SimpleNamespace(boxes=boxes, keypoints=kp)


def test_tracks_and_foot_point():
    tr = results_to_tracks(fake_result())
    assert [t.track_id for t in tr] == [3, 7]
    assert tr[0].foot_point == (30.0, 120.0)      # bottom-centre
    assert tr[0].kpts.shape == (17, 2)


def test_no_ids_gives_empty():
    assert results_to_tracks(fake_result(with_ids=False)) == []


def test_timestamp_format():
    assert fmt_timestamp(74.5) == "00:01:14.50"
    assert fmt_timestamp(3661.25) == "01:01:01.25"
