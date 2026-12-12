"""Optional frame preprocessing for low light."""
import cv2
import numpy as np


def apply_clahe(frame, clip_limit: float = 2.0, tile: int = 8):
    """CLAHE on the luminance channel only (keeps colors natural)."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def darken(frame, gamma: float = 2.0, gain: float = 0.6):
    """Simulate a low-light camera: out = 255 * gain * (x/255)^gamma."""
    x = frame.astype(np.float32) / 255.0
    return np.clip(255.0 * gain * np.power(x, gamma), 0, 255).astype(np.uint8)
