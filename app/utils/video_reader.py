"""Video input with validation. Time always comes from frame index / source FPS."""
import cv2


class VideoReader:
    def __init__(self, path: str):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if self.fps <= 0 or self.width <= 0 or self.height <= 0:
            raise RuntimeError("Invalid video metadata (fps/size). Re-encode with ffmpeg.")

    def frames(self, limit: int = 0):
        """Yields (frame_idx, video_time_sec, frame)."""
        idx = 0
        while True:
            ok, frame = self.cap.read()
            if not ok or (limit and idx >= limit):
                break
            yield idx, idx / self.fps, frame
            idx += 1

    def release(self):
        self.cap.release()


def fmt_timestamp(sec: float) -> str:
    """Seconds -> 'HH:MM:SS.ff' (the assignment's timestamp format)."""
    sec = max(0.0, sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:05.2f}"
