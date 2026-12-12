"""Hour-0 check: environment + video metadata. Usage: python tools/check_env.py [video]"""
import sys
import cv2
import yaml

def main():
    try:
        import torch
        print("torch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("GPU:", torch.cuda.get_device_name(0))
        else:
            print("Running on CPU (fine for now, use frame_limit while developing)")
    except ImportError:
        print("torch not installed yet (installed with ultralytics)")

    path = sys.argv[1] if len(sys.argv) > 1 else yaml.safe_load(open("config/config.yaml"))["video"]["source"]
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"video: {path}\n  resolution: {w}x{h}\n  fps: {fps:.3f}\n  frames: {n}\n  duration: {n / fps:.1f}s")
    if fps <= 0:
        raise SystemExit("Invalid FPS metadata; re-encode the clip with ffmpeg.")

if __name__ == "__main__":
    main()
