# Field test and deployment plan

Record short clips from a proposed camera at several distances and conditions, including empty scenes, people, dogs, livestock, other wildlife, and groups of monkeys. Record site, date, camera resolution, lens, distance estimate, and lighting. Label every monkey on a representative set of frames.

Keep all frames from a recording session in the same dataset split. Reserve entire sites or dates for the final test. Assess recall by distance, precision, false alerts per camera-day, alert latency, and runtime on the intended server. Review missed small monkeys and false positives manually. The public dataset test scores in the README are only a baseline.

Do not build resident-facing alerts until the pilot measures false alerts on monkey-free footage and checks the camera viewing permissions.

## Calibrated inference profiles (`models/best.pt` / `models/best.onnx`)

Select the profile that matches your camera hardware and alert tolerance:

1. **24/7 Municipal RTSP CCTV Stream on VPS (Counting + High-Precision + Alert-Only Snapshots):**
   Uses native `1280px` (GPU) or `960px` ONNX (CPU), threaded zero-lag latest-frame RTSP reading with automatic TCP reconnect, multi-object troop tracking (count without double-counting), and `--save-mode alerts` so continuous video does not fill VPS disk:
   ```bash
   # GPU VPS (models/best.pt)
   monkey-detect --model models/best.pt --source-env CAMERA_URL --camera-id cam-01 \
     --imgsz 1280 --confidence 0.65 --save-mode alerts --min-hits 3 --window 5 --cooldown-seconds 30 \
     --frame-interval 5 --output outputs/cam-01

   # CPU VPS (models/best.onnx — install onnxruntime)
   monkey-detect --model models/best.onnx --source-env CAMERA_URL --camera-id cam-01 \
     --imgsz 960 --confidence 0.55 --save-mode alerts --min-hits 3 --window 5 --cooldown-seconds 30 \
     --frame-interval 12 --output outputs/cam-01
   ```
   Optional: pass `--webhook-env ALERT_WEBHOOK_URL` to POST live JSON records (`monkey_count`, `smoothed_count`, `event_peak_count`, `event_unique_count`, `session_unique_count`) to your team's backend API, and `--roi "x1,y1;x2,y2;x3,y3;x4,y4"` to restrict counting to target rooftops or crop fields. Session totals are written to `summary.json`. See `deploy/monkey-detector.service` for `systemd` supervision.

2. **Balanced Single-Frame / Recorded Video Inspection (No TTA, Default `conf=0.50`):**
   Highest single-frame `valid` precision/F1 balance without TTA latency (`box_f1 = 0.8345`, `box_precision = 89.45%`):
   ```powershell
   python -m monkey_detector --model models/best.pt --source path/to/clip.mp4 --imgsz 1280 --confidence 0.50
   ```

3. **Maximum-Recall Still-Image / Keyframe Audit (TTA Winner @ `960px`):**
   Uses the `valid`-selected TTA configuration (`96.25%` image recall at `--confidence 0.60`; `90.43%` box precision at `--confidence 0.70`):
   ```powershell
   python -m monkey_detector --model models/best.pt --source path/to/frame.jpg --imgsz 960 --tta --confidence 0.60
   ```

4. **CPU / Edge NVR ONNX Runtime Deployment:**
   ```powershell
   python -m monkey_detector --model models/best.onnx --source path/to/video.mp4 --imgsz 960 --confidence 0.45 --min-hits 3 --window 5
   ```
