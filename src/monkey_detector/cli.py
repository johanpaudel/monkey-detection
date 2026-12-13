"""Run a trained YOLO model on a local image, video, or authorized camera."""

import argparse
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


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


def process_image(model, source: str, output: Path, confidence: float) -> None:
    import cv2

    result = model.predict(source, conf=confidence, verbose=False)[0]
    image_path = output / "annotated.jpg"
    if not cv2.imwrite(str(image_path), result.plot()):
        raise RuntimeError("Could not write annotated image")
    (output / "detections.json").write_text(
        json.dumps(detections(result), indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved {image_path} and {output / 'detections.json'}")


def process_video(model, source: str | int, output: Path, confidence: float, interval: int) -> None:
    import cv2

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
                records.write(json.dumps(detections(result, frame_index=frame_index)) + "\n")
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
    args = parser.parse_args(argv)
    if not 0 < args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")
    if args.frame_interval < 1:
        parser.error("--frame-interval must be at least 1")
    if not args.model.is_file():
        parser.error("Model weights file does not exist")
    try:
        input_source = resolve_source(args.source, args.source_env)
    except ValueError as exc:
        parser.error(str(exc))

    from ultralytics import YOLO

    args.output.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.model))
    if isinstance(input_source, str) and Path(urlsplit(input_source).path).suffix.lower() in IMAGE_EXTENSIONS:
        if urlsplit(input_source).scheme:
            parser.error("Use a local image file for still-image inference")
        process_image(model, input_source, args.output, args.confidence)
    else:
        process_video(model, input_source, args.output, args.confidence, args.frame_interval)
    return 0
