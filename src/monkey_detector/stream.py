"""Low-latency live camera reader, RTSP auto-reconnect, and alert webhook client."""

import json
import os
import threading
import time
from typing import Any
from urllib.parse import urlsplit
import urllib.request


def is_live_stream_source(source: str | int) -> bool:
    """Return True for webcams and live network streams (RTSP/HTTP)."""
    if isinstance(source, int):
        return True
    scheme = urlsplit(source).scheme.lower()
    return scheme in {"rtsp", "rtsps", "http", "https"}


def resolve_webhook_url(webhook_env: str | None) -> str | None:
    """Resolve and validate HTTP(S) alert webhook URL from an environment variable."""
    if not webhook_env:
        return None
    url = os.environ.get(webhook_env)
    if not url:
        raise ValueError(f"Environment variable {webhook_env} is empty or missing")
    scheme = urlsplit(url).scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError("Webhook URL must use http or https")
    return url


def send_alert_webhook(url: str, payload: dict, timeout: float = 8.0) -> bool:
    """POST alert JSON payload safely without crashing live monitoring on transient errors."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "monkey-detector/0.1"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= getattr(resp, "status", 200) < 300
    except Exception as exc:
        print(f"[WARN] Webhook delivery failed ({type(exc).__name__})", flush=True)
        return False


class LatestFrameCapture:
    """Background capture thread returning the newest live frame and auto-reconnecting on drop."""

    def __init__(self, source: str | int, *, live_stream: bool = True) -> None:
        import cv2

        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;10000000")
        self._cv2 = cv2
        self.source = source
        self.live_stream = live_stream
        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            self._cap.release()
            raise RuntimeError("Could not open video or camera source")

        fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = fps if 1.0 <= fps <= 240.0 else 5.0

        self._cond = threading.Condition()
        self._stopped = False
        self._seq = 0
        self._latest_ok = False
        self._latest_frame: Any = None
        self._eof = False

        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reconnect(self) -> bool:
        backoff = 1.0
        while not self._stopped:
            try:
                if self._cap is not None:
                    self._cap.release()
            except Exception:
                pass
            time.sleep(backoff)
            if self._stopped:
                return False
            cap = self._cv2.VideoCapture(self.source)
            if cap.isOpened():
                self._cap = cap
                return True
            cap.release()
            backoff = min(8.0, backoff * 2.0)
        return False

    def _reader_loop(self) -> None:
        while not self._stopped:
            ok, frame = self._cap.read()
            if ok and frame is not None:
                with self._cond:
                    self._latest_ok = True
                    self._latest_frame = frame
                    self._seq += 1
                    self._cond.notify_all()
                continue

            if not self.live_stream:
                with self._cond:
                    self._eof = True
                    self._cond.notify_all()
                break

            if not self._reconnect():
                with self._cond:
                    self._eof = True
                    self._cond.notify_all()
                break

    @property
    def is_eof(self) -> bool:
        with self._cond:
            return self._eof or self._stopped

    def read_latest(self, last_seq: int, timeout: float = 10.0) -> tuple[bool, Any, int]:
        """Block briefly until a frame newer than last_seq arrives or the stream closes."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._seq <= last_seq and not self._eof and not self._stopped:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False, None, last_seq
                self._cond.wait(timeout=rem)
            if self._seq > last_seq and self._latest_ok and self._latest_frame is not None:
                return True, self._latest_frame.copy(), self._seq
            return False, None, last_seq

    def release(self) -> None:
        """Stop background capture and release underlying VideoCapture."""
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        self._thread.join(timeout=2.0)
        try:
            if self._cap is not None:
                self._cap.release()
        except Exception:
            pass
