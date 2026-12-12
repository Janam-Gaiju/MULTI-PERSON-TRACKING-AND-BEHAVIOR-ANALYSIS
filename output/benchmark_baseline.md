**Hardware:** device `cpu`, processor `Intel64 Family 6 Model 198 Stepping 2, GenuineIntel`, GPU `None`  
**Source:** 1920x1080 @ 25.0 FPS  
**Model:** `yolo11n-pose.pt` imgsz 960, tracker `config/bytetrack_custom.yaml`  
**Runs:** 3 x 500 frames (full pipeline incl. overlay + video write)  
**Processing FPS:** median 15.4 (min 11.8, max 19.0)

| Stage | median ms/frame | share |
|---|---|---|
| pose_detect_track | 48.14 | 80% |
| analytics | 0.13 | 0% |
| overlay_write | 12.11 | 20% |
| **sum of stages** | **60.38** | 100% |

_Frame decoding is not timed in a stage, so 1000/FPS is slightly larger than the sum._
