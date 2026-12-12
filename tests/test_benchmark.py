from tools.benchmark import build_table


def fake(fps, pose):
    return {
        "processing_fps": fps,
        "stage_ms_per_frame": {"pose_detect_track": pose, "analytics": 0.1, "overlay_write": 10.0},
        "hardware": {"device": "cpu", "processor": "x", "gpu": None},
        "source": {"resolution": [1280, 720], "fps": 25.0},
        "model": {"weights": "w.pt", "imgsz": 960, "tracker": "t.yaml"},
    }


def test_table_uses_median_and_range():
    t = build_table([fake(19.0, 36.0), fake(13.0, 56.0), fake(17.0, 40.0)], 500)
    assert "median 17.0 (min 13.0, max 19.0)" in t
    assert "| pose_detect_track | 40.00 |" in t
    assert "sum of stages" in t
