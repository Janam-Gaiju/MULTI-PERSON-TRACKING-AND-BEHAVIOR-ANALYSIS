"""YOLO pose wrapper. One forward pass gives boxes + keypoints; Ultralytics runs the
ByteTrack/BoT-SORT association inside model.track(), so this class returns tracked Tracks."""
from typing import List

import torch
from ultralytics import YOLO

from app.tracking.tracker import Track, results_to_tracks


class PoseTrackerModel:
    def __init__(self, weights: str, tracker_cfg: str, conf: float = 0.25,
                 imgsz: int = 960, device: str = "auto"):
        if device == "auto":
            device = 0 if torch.cuda.is_available() else "cpu"
        self.device = device
        self.conf = conf
        self.imgsz = imgsz
        self.tracker_cfg = tracker_cfg
        self.model = YOLO(weights)

    def infer(self, frame) -> tuple:
        """Returns (tracks, raw_result). persist=True keeps tracker state between frames."""
        res = self.model.track(
            frame, persist=True, tracker=self.tracker_cfg, classes=[0],
            conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False,
        )[0]
        return results_to_tracks(res), res
