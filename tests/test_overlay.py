import numpy as np

from app.tracking.tracker import Track
from app.visualization.annotator import draw_skeleton


def test_skeleton_draws_only_confident_joints():
    k = np.zeros((17, 2)); k[5] = (40, 40); k[7] = (60, 60)
    c = np.zeros(17); c[5] = 0.9; c[7] = 0.9
    img = np.zeros((100, 100, 3), np.uint8)
    draw_skeleton(img, Track(1, (0, 0, 90, 90), 0.9, k, c))
    assert img.sum() > 0                      # something was drawn
    img2 = np.zeros((100, 100, 3), np.uint8)
    draw_skeleton(img2, Track(1, (0, 0, 90, 90), 0.9, k, np.full(17, 0.1)))
    assert img2.sum() == 0                    # low confidence -> nothing drawn


def test_no_keypoints_is_safe():
    img = np.zeros((50, 50, 3), np.uint8)
    draw_skeleton(img, Track(1, (0, 0, 10, 10), 0.9))
    assert img.sum() == 0
