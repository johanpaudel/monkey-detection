"""Run a trained YOLO model on a local image, video, or authorized camera."""

import argparse
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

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


def filter_boxes_by_roi(
    objects: list[dict],
    roi: list[tuple[float, float]] | None,
    width: int,
    height: int,
) -> list[dict]:
    """Keep detections whose bottom-center falls inside ROI (normalized [0..1] or pixels)."""
    if not roi:
        return objects
    normalized = all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in roi)
    poly = [(x * width, y * height) for x, y in roi] if normalized else roi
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


def process_image(
    model,
    source: str,
    output: Path,
    confidence: float,
    roi: list[tuple[float, float]] | None = None,
) -> None:
    import cv2

    result = model.predict(source, conf=confidence, verbose=False)[0]
    record = detections(result)
    if roi:
        h, w = result.orig_shape[:2]
        record["detections"] = filter_boxes_by_roi(record["detections"], roi, w, h)
        record["count"] = len(record["detections"])
    image_path = output / "annotated.jpg"
    if not cv2.imwrite(str(image_path), result.plot()):
        raise RuntimeError("Could not write annotated image")
    (output / "detections.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved {image_path} and {output / 'detections.json'}")


def process_video(
    model,
    source: str | int,
    output: Path,
    confidence: float,
    interval: int,
    *,
    roi: list[tuple[float, float]] | None = None,
    temporal: TemporalAlertFilter | None = None,
) -> None:
    import cv2
    import time

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError("Could not open video or camera source")
    writer = None
    frame_index = 0
    recorded = 0
    try:
        with (output / "detections.jsonl").open("w", encoding="utf-8") as records:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frame_index += 1
                if (frame_index - 1) % interval:
                    continue
                result = model.predict(frame, conf=confidence, verbose=False)[0]
                record = detections(result, frame_index=frame_index)
                if roi:
                    h, w = frame.shape[:2]
                    record["detections"] = filter_boxes_by_roi(record["detections"], roi, w, h)
                    record["count"] = len(record["detections"])
                if temporal is not None:
                    record["alert"] = temporal.update(record["count"] > 0, time.monotonic())
                annotated = result.plot()
                if writer is None:
                    height, width = annotated.shape[:2]
                    fps = capture.get(cv2.CAP_PROP_FPS)
                    fps = fps / interval if 1 <= fps <= 240 else 5.0
                    writer = cv2.VideoWriter(
                        str(output / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                        fps, (width, height),
                    )
                    if not writer.isOpened():
                        raise RuntimeError("Could not create output video")
                writer.write(annotated)
                records.write(json.dumps(record) + "\n")
                recorded += 1
    except KeyboardInterrupt:
        print("Camera capture stopped")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    print(f"Saved {recorded} processed frames in {output}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Trained YOLO weights (.pt)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", help="Image/video path or local webcam number")
    source.add_argument("--source-env", help="Name of environment variable holding camera URL")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--confidence", type=float, default=0.4)
    parser.add_argument("--frame-interval", type=int, default=5, help="Process every Nth video frame")
    parser.add_argument("--min-hits", type=int, default=1, help="Frames in window required to alert")
    parser.add_argument("--window", type=int, default=1, help="Sliding frame window for temporal filter")
    parser.add_argument("--cooldown-seconds", type=float, default=0.0, help="Cooldown between alerts")
    parser.add_argument("--roi", default=None, help="Optional polygon 'x1,y1;x2,y2;x3,y3'")
    args = parser.parse_args(argv)
    if not 0 < args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")
    if args.frame_interval < 1:
        parser.error("--frame-interval must be at least 1")
    if not args.model.is_file():
        parser.error("Model weights file does not exist")
    try:
        input_source = resolve_source(args.source, args.source_env)
        roi = parse_roi(args.roi)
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
        process_image(model, input_source, args.output, args.confidence, roi=roi)
    else:
        process_video(
            model, input_source, args.output, args.confidence, args.frame_interval,
            roi=roi, temporal=temporal,
        )
    return 0
