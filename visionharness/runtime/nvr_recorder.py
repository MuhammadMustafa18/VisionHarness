"""Rolling 24/7 NVR segment recorder with automatic disk-quota retention."""

import os
import time
from typing import Any, Dict, List, Optional
import cv2
import numpy as np

DATA_DIR = os.getenv("VISIONHARNESS_DATA_DIR", ".")
NVR_DIR = os.path.join(DATA_DIR, "output", "nvr")
DEFAULT_MAX_MB = float(os.getenv("VISIONHARNESS_NVR_MAX_MB", "1024"))


def list_nvr_segments(session_id: Optional[str] = None, limit: int = 60) -> List[Dict[str, Any]]:
    """List recorded MP4 NVR segments (newest first)."""
    if not os.path.isdir(NVR_DIR):
        return []
    out: List[Dict[str, Any]] = []
    sids = [session_id] if session_id else sorted(os.listdir(NVR_DIR))
    for sid in sids:
        sdir = os.path.join(NVR_DIR, str(sid))
        if not os.path.isdir(sdir):
            continue
        for fname in os.listdir(sdir):
            if not fname.lower().endswith(".mp4"):
                continue
            fpath = os.path.join(sdir, fname)
            try:
                st = os.stat(fpath)
                out.append(
                    {
                        "session_id": sid,
                        "filename": fname,
                        "url": f"/output/nvr/{sid}/{fname}",
                        "timestamp": st.st_mtime,
                        "size_mb": round(st.st_size / (1024 * 1024), 2),
                    }
                )
            except OSError:
                continue
    out.sort(key=lambda x: x["timestamp"], reverse=True)
    return out[:max(1, int(limit))]


def enforce_nvr_quota(max_mb: float = DEFAULT_MAX_MB) -> int:
    """Delete oldest NVR segments across all cameras if total disk usage exceeds `max_mb`."""
    if not os.path.isdir(NVR_DIR):
        return 0
    files: List[tuple] = []
    total_bytes = 0
    for root, _, fnames in os.walk(NVR_DIR):
        for fn in fnames:
            if not fn.lower().endswith(".mp4"):
                continue
            p = os.path.join(root, fn)
            try:
                st = os.stat(p)
                files.append((st.st_mtime, st.st_size, p))
                total_bytes += st.st_size
            except OSError:
                continue

    limit_bytes = max(50.0, float(max_mb)) * 1024 * 1024
    if total_bytes <= limit_bytes:
        return 0

    files.sort(key=lambda x: x[0])  # oldest first
    removed = 0
    for _, sz, path in files:
        if total_bytes <= limit_bytes:
            break
        try:
            os.remove(path)
            total_bytes -= sz
            removed += 1
        except OSError:
            pass
    return removed


class RollingNVRRecorder:
    """Writes rolling MP4 segments for a single LiveCameraWorker."""

    def __init__(
        self,
        session_id: str,
        segment_sec: float = 60.0,
        target_fps: float = 6.0,
        max_total_mb: float = DEFAULT_MAX_MB,
    ) -> None:
        self.session_id = session_id
        self.segment_sec = max(10.0, float(segment_sec))
        self.target_fps = max(1.0, min(15.0, float(target_fps)))
        self.max_total_mb = max_total_mb
        self._writer: Optional[cv2.VideoWriter] = None
        self._segment_start: float = 0.0
        self._last_write: float = 0.0
        self._size_wh: Optional[tuple] = None

    def _open_new_segment(self, w: int, h: int) -> None:
        self.close()
        out_dir = os.path.join(NVR_DIR, self.session_id)
        os.makedirs(out_dir, exist_ok=True)
        ts_ms = int(time.time() * 1000)
        path = os.path.join(out_dir, f"seg_{ts_ms}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(path, fourcc, self.target_fps, (w, h))
        self._segment_start = time.time()
        self._size_wh = (w, h)
        enforce_nvr_quota(self.max_total_mb)

    def write_frame(self, frame: np.ndarray) -> None:
        now = time.time()
        if (now - self._last_write) < (1.0 / self.target_fps):
            return
        h, w = frame.shape[:2]
        if (
            self._writer is None
            or self._size_wh != (w, h)
            or (now - self._segment_start) >= self.segment_sec
        ):
            self._open_new_segment(w, h)
        if self._writer is not None and self._writer.isOpened():
            self._writer.write(frame)
            self._last_write = now

    def close(self) -> None:
        if self._writer is not None:
            try:
                self._writer.release()
            except Exception:
                pass
            self._writer = None
