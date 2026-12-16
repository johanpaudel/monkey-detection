"""Run a trained YOLO model on a local image, video, or authorized camera."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time
from urllib.parse import urlsplit

from monkey_detector.stream import (
    LatestFrameCapture,
    is_live_stream_source,
    resolve_webhook_url,
    send_alert_webhook,
)
from monkey_detector.tracker import MonkeyTracker

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_roi(spec: str | None) -> list[tuple[float, float]] | None:
    """Parse semicolon-separated polygon vertices 'x1,y1;x2,y2;...'."""
    if not spec:
        return None
    pts = []
    for token in spec.split(";"):
        token = token.strip()
        if not token:
            continue
        x_s, y_s = token.split(",")
        pts.append((float(x_s), float(y_s)))
    if len(pts) < 3:
        raise ValueError("ROI polygon requires at least 3 vertices")
    return pts


def point_in_polygon(x: float, y: float, polygon: list[tuple[float, float]]) -> bool:
    inside = False
    j = len(polygon) - 1
    for i, (xi, yi) in enumerate(polygon):
        xj, yj = polygon[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _scale_roi_pixels(
    roi: list[tuple[float, float]],
    width: int,
    height: int,
) -> list[tuple[float, float]]:
    normalized = all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in roi)
    return [(x * width, y * height) for x, y in roi] if normalized else roi


def filter_boxes_by_roi(
    objects: list[dict],
    roi: list[tuple[float, float]] | None,
    width: int,
    height: int,
) -> list[dict]:
    """Keep detections whose bottom-center falls inside ROI (normalized [0..1] or pixels)."""
    if not roi:
        return objects
    poly = _scale_roi_pixels(roi, width, height)
    kept = []
    for obj in objects:
        x1, y1, x2, y2 = obj["xyxy"]
        cx, cy = (x1 + x2) / 2.0, y2
        if point_in_polygon(cx, cy, poly):
            kept.append(obj)
    return kept


class TemporalAlertFilter:
    """Require min_hits positive frames inside window, gated by cooldown_seconds."""

    def __init__(self, min_hits: int = 1, window: int = 1, cooldown_seconds: float = 0.0) -> None:
        if min_hits < 1 or window < min_hits:
            raise ValueError("window must be >= min_hits >= 1")
        if cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be non-negative")
        self.min_hits = min_hits
        self.window = window
        self.cooldown_seconds = cooldown_seconds
        self._history: list[bool] = []
        self._last_alert_time: float | None = None

    def update(self, has_detection: bool, timestamp: float) -> bool:
        self._history.append(bool(has_detection))
        if len(self._history) > self.window:
            self._history.pop(0)
        if sum(self._history) < self.min_hits:
            return False
        if self._last_alert_time is not None and (timestamp - self._last_alert_time) < self.cooldown_seconds:
            return False
        self._last_alert_time = timestamp
        return True


def resolve_source(source: str | None, source_env: str | None) -> str | int:
    """Resolve source without including camera credentials in diagnostics."""
    if bool(source) == bool(source_env):
        raise ValueError("Provide exactly one of --source or --source-env")
    if source_env:
        source = os.environ.get(source_env)
        if not source:
            raise ValueError(f"Environment variable {source_env} is empty or missing")
    assert source is not None
    if source.isdecimal():
        return int(source)
    if Path(source).is_file():
        return source
    parsed = urlsplit(source)
    if parsed.scheme and parsed.scheme not in {"rtsp", "rtsps", "http", "https"}:
        raise ValueError("Unsupported source URL scheme")
    if not parsed.scheme:
        raise ValueError("Source file does not exist")
    return source


def detections(result, *, frame_index: int | None = None) -> dict:
    """Create a portable record from an Ultralytics result."""
    objects = []
    for box in result.boxes:
        class_id = int(box.cls.item())
        objects.append({
            "class_id": class_id,
            "class_name": str(result.names[class_id]),
            "confidence": round(float(box.conf.item()), 4),
            "xyxy": [round(float(v), 2) for v in box.xyxy[0].tolist()],
        })
    record = {"detections": objects, "count": len(objects)}
    if frame_index is not None:
        record["frame_index"] = frame_index
    return record


def render_annotated_frame(
    frame_bgr,
    detections_list: list[dict],
    counts: dict[str, int],
    roi: list[tuple[float, float]] | None = None,
    *,
    is_video: bool = True,
):
    """Draw ROI polygon, filtered detection boxes with track IDs, and live count HUD."""
    import cv2
    import numpy as np

    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, min(w, h) // 320)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.5, min(w, h) / 1100.0)

    if roi:
        poly = _scale_roi_pixels(roi, w, h)
        pts = np.array([[int(round(px)), int(round(py))] for px, py in poly], dtype=np.int32)
        cv2.polylines(canvas, [pts.reshape((-1, 1, 2))], isClosed=True, color=(255, 220, 0), thickness=thickness)

    for obj in detections_list:
        x1, y1, x2, y2 = [int(round(v)) for v in obj["xyxy"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        tid = obj.get("track_id")
        label = f"monkey #{tid} {obj['confidence']:.2f}" if tid is not None else f"monkey {obj['confidence']:.2f}"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (50, 235, 80), thickness)
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, max(1, thickness - 1))
        ty1 = max(0, y1 - th - 8)
        cv2.rectangle(canvas, (x1, ty1), (min(w - 1, x1 + tw + 8), y1), (20, 130, 40), -1)
        cv2.putText(canvas, label, (x1 + 4, max(th + 2, y1 - 4)), font, font_scale, (255, 255, 255), max(1, thickness - 1), cv2.LINE_AA)

    if is_video:
        hud = (
            f"Monkeys: {counts['monkey_count']} | Smooth: {counts['smoothed_count']} "
            f"| Raid Peak: {counts['event_peak_count']} | Raid Unique: {counts['event_unique_count']}"
        )
    else:
        hud = f"Monkeys Counted: {counts['monkey_count']}"

    hud_scale = max(0.55, min(w, h) / 950.0)
    (hw, hh), _ = cv2.getTextSize(hud, font, hud_scale, 2)
    overlay = canvas.copy()
    cv2.rectangle(overlay, (8, 8), (min(w - 8, hw + 26), hh + 24), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0.0, canvas)
    cv2.putText(canvas, hud, (16, hh + 15), font, hud_scale, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def process_image(
    model,
    source: str,
    output: Path,
    confidence: float,
    roi: list[tuple[float, float]] | None = None,
    *,
    imgsz: int | None = None,
    iou: float = 0.60,
    tta: bool = False,
) -> None:
    import cv2

    predict_kwargs = {"conf": confidence, "iou": iou, "verbose": False}
    if imgsz is not None:
        predict_kwargs["imgsz"] = imgsz
    if tta:
        predict_kwargs["augment"] = True
    result = model.predict(source, **predict_kwargs)[0]
    record = detections(result)
    h, w = result.orig_shape[:2]
    if roi:
        record["detections"] = filter_boxes_by_roi(record["detections"], roi, w, h)
        record["count"] = len(record["detections"])
    record["monkey_count"] = record["count"]

    frame_bgr = getattr(result, "orig_img", None)
    if frame_bgr is None:
        frame_bgr = cv2.imread(source)
    annotated = (
        render_annotated_frame(frame_bgr, record["detections"], {"monkey_count": record["monkey_count"]}, roi=roi, is_video=False)
        if frame_bgr is not None
        else result.plot()
    )
    image_path = output / "annotated.jpg"
    if not cv2.imwrite(str(image_path), annotated):
        raise RuntimeError("Could not write annotated image")
    (output / "detections.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Counted {record['monkey_count']} monkey(s); saved {image_path} and {output / 'detections.json'}")


def _save_alert_snapshot(output: Path, camera_id: str, monkey_count: int, annotated_bgr) -> Path:
    import cv2

    alerts_dir = output / "alerts"
    alerts_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    safe_cam = re.sub(r"[^A-Za-z0-9_.-]+", "_", camera_id)
    snap_path = alerts_dir / f"alert_{stamp}_{safe_cam}_n{monkey_count}.jpg"
    if not cv2.imwrite(str(snap_path), annotated_bgr):
        raise RuntimeError("Could not write alert snapshot image")
    return snap_path


def process_video(
    model,
    source: str | int,
    output: Path,
    confidence: float,
    interval: int,
    *,
    roi: list[tuple[float, float]] | None = None,
    temporal: TemporalAlertFilter | None = None,
    imgsz: int | None = None,
    iou: float = 0.60,
    tta: bool = False,
    camera_id: str = "cam-01",
    save_mode: str = "all",
    live_latest: bool | None = None,
    track_min_hits: int = 2,
    track_max_age: int = 8,
    event_gap_seconds: float = 60.0,
    webhook_url: str | None = None,
) -> None:
    import cv2

    use_latest = is_live_stream_source(source) if live_latest is None else live_latest
    if use_latest:
        capture = LatestFrameCapture(source, live_stream=is_live_stream_source(source))
        cap_fps = capture.fps
    else:
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            raise RuntimeError("Could not open video or camera source")
        raw_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        cap_fps = raw_fps if 1.0 <= raw_fps <= 240.0 else 5.0

    tracker = MonkeyTracker(
        min_hits=track_min_hits,
        max_age=track_max_age,
        event_gap_seconds=event_gap_seconds,
    )
    predict_kwargs = {"conf": confidence, "iou": iou, "verbose": False}
    if imgsz is not None:
        predict_kwargs["imgsz"] = imgsz
    if tta:
        predict_kwargs["augment"] = True

    writer = None
    frame_index = 0
    last_seq = 0
    recorded = 0
    alerts_triggered = 0
    latest_counts = {
        "monkey_count": 0,
        "smoothed_count": 0,
        "event_peak_count": 0,
        "event_unique_count": 0,
        "session_peak_count": 0,
        "session_unique_count": 0,
    }
    target_step_seconds = interval / cap_fps if use_latest else 0.0

    try:
        with (output / "detections.jsonl").open("w", encoding="utf-8") as records:
            while True:
                t_loop_start = time.monotonic()
                if use_latest:
                    ok, frame, seq = capture.read_latest(last_seq, timeout=10.0)
                    if not ok:
                        if capture.is_eof:
                            break
                        continue
                    last_seq = seq
                    frame_index = seq
                else:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    frame_index += 1
                    if (frame_index - 1) % interval:
                        continue

                now_mono = time.monotonic()
                now_utc = datetime.now(timezone.utc).isoformat()
                h, w = frame.shape[:2]
                result = model.predict(frame, **predict_kwargs)[0]
                record = detections(result, frame_index=frame_index)
                if roi:
                    record["detections"] = filter_boxes_by_roi(record["detections"], roi, w, h)
                    record["count"] = len(record["detections"])

                latest_counts = tracker.update(record["detections"], w, h, now_mono)
                record.update({
                    "camera_id": camera_id,
                    "timestamp_utc": now_utc,
                    **latest_counts,
                })
                if temporal is not None:
                    record["alert"] = temporal.update(latest_counts["monkey_count"] > 0, now_mono)
                    should_emit = record["alert"]
                else:
                    should_emit = latest_counts["monkey_count"] > 0

                annotated = None
                if save_mode in {"all", "alerts"} and (save_mode == "all" or should_emit):
                    annotated = render_annotated_frame(
                        frame, record["detections"], latest_counts, roi=roi, is_video=True
                    )

                snap_path: Path | None = None
                if should_emit:
                    alerts_triggered += 1
                    if save_mode in {"all", "alerts"} and annotated is not None:
                        snap_path = _save_alert_snapshot(output, camera_id, latest_counts["monkey_count"], annotated)
                        record["alert_snapshot"] = str(snap_path)
                    if webhook_url:
                        send_alert_webhook(webhook_url, dict(record))

                if save_mode == "all" and annotated is not None:
                    if writer is None:
                        height, width = annotated.shape[:2]
                        out_fps = max(1.0, cap_fps / interval)
                        writer = cv2.VideoWriter(
                            str(output / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                            out_fps, (width, height),
                        )
                        if not writer.isOpened():
                            raise RuntimeError("Could not create output video")
                    writer.write(annotated)

                records.write(json.dumps(record) + "\n")
                records.flush()
                recorded += 1

                if use_latest and target_step_seconds > 0:
                    rem = target_step_seconds - (time.monotonic() - t_loop_start)
                    if rem > 0.01:
                        time.sleep(rem)
    except KeyboardInterrupt:
        print("Camera capture stopped")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        summary = {
            "camera_id": camera_id,
            "processed_frames": recorded,
            "alerts_triggered": alerts_triggered,
            "session_peak_count": latest_counts["session_peak_count"],
            "session_unique_count": latest_counts["session_unique_count"],
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"Saved {recorded} processed frames in {output} | "
        f"session_peak={latest_counts['session_peak_count']}, "
        f"session_unique={latest_counts['session_unique_count']}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Trained YOLO weights (.pt or .onnx)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", help="Image/video path or local webcam number")
    source.add_argument("--source-env", help="Name of environment variable holding camera URL")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--confidence", type=float, default=0.50)
    parser.add_argument("--iou", type=float, default=0.60, help="NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=None, help="Optional inference image size override (e.g. 960 or 1280)")
    parser.add_argument("--tta", action="store_true", help="Enable multi-scale test-time augmentation (augment=True)")
    parser.add_argument("--frame-interval", type=int, default=5, help="Process every Nth video frame")
    parser.add_argument("--camera-id", default="cam-01", help="Camera identifier attached to output records and snapshots")
    parser.add_argument("--save-mode", choices=("all", "alerts", "none"), default="all", help="Media output mode (use 'alerts' for 24/7 VPS runs)")
    parser.add_argument("--no-live-latest", action="store_true", help="Disable threaded latest-frame buffering on live streams")
    parser.add_argument("--track-min-hits", type=int, default=2, help="Detections needed to confirm a tracked monkey ID")
    parser.add_argument("--track-max-age", type=int, default=8, help="Missed sampled frames before dropping a track")
    parser.add_argument("--event-gap-seconds", type=float, default=60.0, help="Quiet seconds separating distinct troop visits")
    parser.add_argument("--min-hits", type=int, default=1, help="Frames in window required to alert")
    parser.add_argument("--window", type=int, default=1, help="Sliding frame window for temporal filter")
    parser.add_argument("--cooldown-seconds", type=float, default=0.0, help="Cooldown between alerts")
    parser.add_argument("--roi", default=None, help="Optional polygon 'x1,y1;x2,y2;x3,y3'")
    parser.add_argument("--webhook-env", default=None, help="Name of environment variable holding HTTP(S) alert webhook URL")
    args = parser.parse_args(argv)
    if not 0 < args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")
    if not 0 < args.iou <= 1:
        parser.error("--iou must be between 0 and 1")
    if args.imgsz is not None and args.imgsz < 32:
        parser.error("--imgsz must be at least 32")
    if args.frame_interval < 1:
        parser.error("--frame-interval must be at least 1")
    if args.track_min_hits < 1 or args.track_max_age < 0 or args.event_gap_seconds < 0:
        parser.error("Invalid tracker configuration")
    if not args.model.is_file():
        parser.error("Model weights file does not exist")
    try:
        input_source = resolve_source(args.source, args.source_env)
        roi = parse_roi(args.roi)
        webhook_url = resolve_webhook_url(args.webhook_env)
        temporal = (
            TemporalAlertFilter(args.min_hits, args.window, args.cooldown_seconds)
            if (args.min_hits > 1 or args.window > 1 or args.cooldown_seconds > 0)
            else None
        )
    except ValueError as exc:
        parser.error(str(exc))

    from ultralytics import YOLO

    args.output.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.model))
    if isinstance(input_source, str) and Path(urlsplit(input_source).path).suffix.lower() in IMAGE_EXTENSIONS:
        if urlsplit(input_source).scheme:
            parser.error("Use a local image file for still-image inference")
        process_image(
            model, input_source, args.output, args.confidence,
            roi=roi, imgsz=args.imgsz, iou=args.iou, tta=args.tta,
        )
    else:
        process_video(
            model, input_source, args.output, args.confidence, args.frame_interval,
            roi=roi, temporal=temporal, imgsz=args.imgsz, iou=args.iou, tta=args.tta,
            camera_id=args.camera_id, save_mode=args.save_mode,
            live_latest=False if args.no_live_latest else None,
            track_min_hits=args.track_min_hits, track_max_age=args.track_max_age,
            event_gap_seconds=args.event_gap_seconds, webhook_url=webhook_url,
        )
    return 0
