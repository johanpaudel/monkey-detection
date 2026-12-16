"""Offline adapter for a provisioned, operator-verified model. No upload or URL input."""

import hashlib
from pathlib import Path

from .cli import detections


class LocalDetector:
    def __init__(self, expected_sha256, version, device="cpu"):
        import numpy as np

        path = Path("models/best.pt")
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing provisioned weights")
        with path.open("rb") as weights:
            actual = hashlib.file_digest(weights, "sha256").hexdigest()
        if not version or actual != expected_sha256:
            raise ValueError("Model verification failed")
        from ultralytics import YOLO

        self.model = YOLO(str(path))
        if self.model.names != {0: "monkey"}:
            raise ValueError("Unexpected label mapping")
        self.version, self.device = version, device
        self.predict(np.zeros((640, 640, 3), dtype=np.uint8))

    def predict(self, image):
        height, width = image.shape[:2]
        result = self.model.predict(
            image, device=self.device, verbose=False, save=False
        )[0]
        return [
            [x / width, y / height, r / width, b / height, obj["confidence"]]
            for obj in detections(result)["detections"]
            for x, y, r, b in [obj["xyxy"]]
        ]
