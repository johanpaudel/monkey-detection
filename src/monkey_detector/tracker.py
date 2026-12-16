"""Multi-object monkey counting and raid-event troop tracking."""

from collections import deque
from dataclasses import dataclass
import math
import statistics


def bbox_iou_xyxy(a: list[float], b: list[float]) -> float:
    """Compute IoU between two [x1, y1, x2, y2] pixel boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _normalized_center_distance(a: list[float], b: list[float], diag: float) -> float:
    ax, ay = (a[0] + a[2]) * 0.5, (a[1] + a[3]) * 0.5
    bx, by = (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5
    return math.hypot(ax - bx, ay - by) / max(1.0, diag)


@dataclass
class _Track:
    internal_id: int
    xyxy: list[float]
    hits: int = 1
    missed: int = 0
    confirmed_id: int | None = None


class MonkeyTracker:
    """Track and count monkeys across sampled frames without double-counting."""

    def __init__(
        self,
        *,
        iou_threshold: float = 0.25,
        max_center_dist: float = 0.22,
        min_hits: int = 2,
        max_age: int = 8,
        smooth_window: int = 5,
        event_gap_seconds: float = 60.0,
    ) -> None:
        if min_hits < 1 or max_age < 0 or smooth_window < 1 or event_gap_seconds < 0:
            raise ValueError("Invalid tracker parameters")
        self.iou_threshold = iou_threshold
        self.max_center_dist = max_center_dist
        self.min_hits = min_hits
        self.max_age = max_age
        self.smooth_window = smooth_window
        self.event_gap_seconds = event_gap_seconds

        self._next_internal_id = 1
        self._next_confirmed_id = 1
        self._tracks: list[_Track] = []
        self._history: deque[int] = deque(maxlen=smooth_window)
        self._last_seen_time: float | None = None
        self._event_peak_count = 0
        self._session_peak_count = 0
        self._event_confirmed_ids: set[int] = set()
        self._session_confirmed_ids: set[int] = set()

    def _maybe_confirm(self, track: _Track) -> None:
        if track.confirmed_id is None and track.hits >= self.min_hits:
            track.confirmed_id = self._next_confirmed_id
            self._next_confirmed_id += 1
        if track.confirmed_id is not None:
            self._event_confirmed_ids.add(track.confirmed_id)
            self._session_confirmed_ids.add(track.confirmed_id)

    def _reset_event(self) -> None:
        self._event_confirmed_ids.clear()
        self._event_peak_count = 0

    def update(
        self,
        detections_list: list[dict],
        width: int,
        height: int,
        timestamp: float,
    ) -> dict[str, int]:
        """Match detections to active tracks, attach track_id, and return counts."""
        if (
            self._last_seen_time is not None
            and (timestamp - self._last_seen_time) >= self.event_gap_seconds
        ):
            self._reset_event()
            if detections_list:
                self._tracks.clear()

        diag = math.hypot(max(1.0, float(width)), max(1.0, float(height)))
        candidates: list[tuple[float, int, int]] = []
        for ti, tr in enumerate(self._tracks):
            for di, det in enumerate(detections_list):
                box = det["xyxy"]
                iou = bbox_iou_xyxy(tr.xyxy, box)
                dist = _normalized_center_distance(tr.xyxy, box, diag)
                if iou >= self.iou_threshold or dist <= self.max_center_dist:
                    prox = max(0.0, 1.0 - dist / max(1e-6, self.max_center_dist))
                    candidates.append((iou + 0.35 * prox, ti, di))

        candidates.sort(key=lambda item: -item[0])
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        for _, ti, di in candidates:
            if ti in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(ti)
            matched_dets.add(di)
            tr = self._tracks[ti]
            det = detections_list[di]
            tr.xyxy = list(det["xyxy"])
            tr.hits += 1
            tr.missed = 0
            self._maybe_confirm(tr)
            det["track_id"] = tr.confirmed_id

        surviving: list[_Track] = []
        for ti, tr in enumerate(self._tracks):
            if ti in matched_tracks:
                surviving.append(tr)
                continue
            tr.missed += 1
            if tr.missed <= self.max_age:
                surviving.append(tr)
        self._tracks = surviving

        for di, det in enumerate(detections_list):
            if di in matched_dets:
                continue
            tr = _Track(internal_id=self._next_internal_id, xyxy=list(det["xyxy"]))
            self._next_internal_id += 1
            self._maybe_confirm(tr)
            det["track_id"] = tr.confirmed_id
            self._tracks.append(tr)

        current_count = len(detections_list)
        if current_count > 0:
            self._last_seen_time = timestamp
        self._event_peak_count = max(self._event_peak_count, current_count)
        self._session_peak_count = max(self._session_peak_count, current_count)
        self._history.append(current_count)
        smoothed_count = int(round(statistics.median(self._history)))

        return {
            "monkey_count": current_count,
            "smoothed_count": smoothed_count,
            "event_peak_count": self._event_peak_count,
            "event_unique_count": max(self._event_peak_count, len(self._event_confirmed_ids)),
            "session_peak_count": self._session_peak_count,
            "session_unique_count": max(self._session_peak_count, len(self._session_confirmed_ids)),
        }
