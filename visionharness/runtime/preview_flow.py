from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np


MAX_REPLAY_FRAMES = 30
MAX_TRACKS = 12
FLOW_EDGE = 320
FLOW_BUDGET_S = 0.006
FLOW_OPTIONS = {
    "winSize": (15, 15),
    "maxLevel": 2,
    "criteria": (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 12, 0.03),
}


@dataclass
class _Track:
    box: np.ndarray
    points: np.ndarray


class PreviewOpticalFlow:
    """Follow existing boxes through the actual frames used by the preview."""

    def __init__(self):
        self._anchor_seq = -1
        self._seq = -1
        self._tracks: dict[int, _Track] = {}
        self._gray_frames: OrderedDict[int, np.ndarray] = OrderedDict()
        self._scale = np.ones(4, dtype=np.float32)
        self._source_size = (0, 0)

    def _gray(self, seq: int, frame: np.ndarray) -> np.ndarray:
        cached = self._gray_frames.get(seq)
        if cached is not None:
            self._gray_frames.move_to_end(seq)
            return cached
        height, width = frame.shape[:2]
        ratio = min(1.0, FLOW_EDGE / max(width, height))
        if ratio < 1.0:
            size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._gray_frames[seq] = gray
        if len(self._gray_frames) > MAX_REPLAY_FRAMES:
            self._gray_frames.popitem(last=False)
        return gray

    def _seed(self, seq: int, frame: np.ndarray, ids: np.ndarray, boxes: np.ndarray) -> None:
        self._anchor_seq = self._seq = seq
        self._tracks = {}
        self._source_size = frame.shape[:2]
        gray = self._gray(seq, frame)
        height, width = gray.shape
        source_height, source_width = self._source_size
        self._scale = np.array([width / source_width, height / source_height] * 2, dtype=np.float32)
        sizes = boxes[:, 2:] - boxes[:, :2]
        for index in np.argsort(-(sizes[:, 0] * sizes[:, 1]))[:MAX_TRACKS]:
            if ids[index] < 0:
                continue
            box = boxes[index].astype(np.float32) * self._scale
            if not np.all(np.isfinite(box)):
                continue
            inset = (box[2:] - box[:2]) * 0.12
            left, top = np.maximum(box[:2] + inset, 0).astype(int)
            right, bottom = np.minimum(box[2:] - inset, (width, height)).astype(int)
            if right - left < 5 or bottom - top < 5:
                continue
            points = cv2.goodFeaturesToTrack(gray[top:bottom, left:right], 8, 0.025, 3)
            if points is not None and len(points) >= 3:
                points += np.array([left, top], dtype=np.float32)
                self._tracks[int(ids[index])] = _Track(box, points)

    def _step(self, seq: int, frame: np.ndarray) -> None:
        if frame.shape[:2] != self._source_size:
            self._tracks.clear()
            return
        previous = self._gray_frames[self._seq]
        current = self._gray(seq, frame)
        points = np.concatenate([track.points for track in self._tracks.values()])
        moved, forward, patch_error = cv2.calcOpticalFlowPyrLK(previous, current, points, None, **FLOW_OPTIONS)
        if moved is None or forward is None or patch_error is None:
            self._tracks.clear()
            return
        valid_forward = (
            forward.ravel().astype(bool) & np.isfinite(moved).all(axis=(1, 2)) & (patch_error.ravel() <= 24.0)
        )
        candidates = np.flatnonzero(valid_forward)
        if len(candidates) < 3:
            self._tracks.clear()
            return
        back, backward, _ = cv2.calcOpticalFlowPyrLK(current, previous, moved[candidates], None, **FLOW_OPTIONS)
        if back is None or backward is None:
            self._tracks.clear()
            return
        round_trip = np.linalg.norm((points[candidates] - back).reshape(-1, 2), axis=1)
        valid = np.zeros(len(points), dtype=bool)
        valid[candidates] = backward.ravel().astype(bool) & (round_trip <= 1.5)

        offset = 0
        surviving: dict[int, _Track] = {}
        for track_id, track in self._tracks.items():
            end = offset + len(track.points)
            source = points[offset:end, 0][valid[offset:end]]
            target = moved[offset:end, 0][valid[offset:end]]
            offset = end
            if len(source) < 3:
                continue
            displacement = target - source
            residual = np.linalg.norm(displacement - np.median(displacement, axis=0), axis=1)
            consistent = residual <= max(2.0, float(np.median(residual)) * 2.5)
            source, target = source[consistent], target[consistent]
            if len(source) < 3:
                continue
            old_center = np.median(source, axis=0)
            new_center = np.median(target, axis=0)
            radius = np.linalg.norm(source - old_center, axis=1)
            spread = radius >= 3.0
            scale = 1.0
            if np.count_nonzero(spread) >= 3:
                new_radius = np.linalg.norm(target - new_center, axis=1)
                scale = float(np.clip(np.median(new_radius[spread] / radius[spread]), 0.9, 1.12))
            box = (track.box.reshape(2, 2) - old_center) * scale + new_center
            surviving[track_id] = _Track(box.reshape(4), target[:, None, :].copy())
        self._seq = seq
        self._tracks = surviving

    def advance(
        self,
        anchor_seq: int,
        anchor_frame: np.ndarray,
        ids: np.ndarray,
        boxes: np.ndarray,
        frames: list[tuple[int, np.ndarray]],
        target_seq: int,
        on_frame: Callable[[int, dict[int, np.ndarray]], None] | None = None,
    ) -> dict[int, np.ndarray]:
        if not 0 < target_seq - anchor_seq <= MAX_REPLAY_FRAMES:
            return {}
        deadline = perf_counter() + FLOW_BUDGET_S
        try:
            if anchor_seq != self._anchor_seq:
                self._seed(anchor_seq, anchor_frame, ids, boxes)
            for seq, frame in frames:
                if seq <= self._seq:
                    continue
                if seq > target_seq or not self._tracks or perf_counter() >= deadline:
                    break
                if seq != self._seq + 1:
                    self._tracks.clear()
                    break
                self._step(seq, frame)
                if on_frame is not None and self._tracks:
                    on_frame(seq, {track_id: track.box / self._scale for track_id, track in self._tracks.items()})
        except cv2.error:
            self._tracks.clear()
        if self._seq != target_seq:
            return {}
        return {track_id: track.box / self._scale for track_id, track in self._tracks.items()}

    def has_pending_frames(self, target_seq: int) -> bool:
        return bool(self._tracks) and self._seq < target_seq <= self._anchor_seq + MAX_REPLAY_FRAMES
