"""Reusable lower-resolution copies for local video previews."""

import hashlib
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import cv2


_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def preview_cache_path(source: str, max_width: int) -> Path:
    path = Path(source).resolve()
    stat = path.stat()
    identity = f"{path}\0{stat.st_size}\0{stat.st_mtime_ns}\0{max_width}\0v1"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    root = Path(os.getenv("VISIONHARNESS_DATA_DIR", ".")) / "cache" / "video_previews"
    return root / f"{digest}.mp4"


def prepare_video_preview(source: str, max_width: int, should_continue) -> str:
    """Return a cached preview path, or the original when no copy can be made."""
    if max_width <= 0 or not Path(source).is_file():
        return source
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return source

    try:
        destination = preview_cache_path(source, max_width)
    except OSError:
        return source
    with _locks_guard:
        lock = _locks.setdefault(str(destination), threading.Lock())
    while should_continue():
        if lock.acquire(timeout=0.2):
            break
    else:
        return source

    try:
        if destination.is_file():
            return str(destination)
        capture = cv2.VideoCapture(source)
        try:
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(capture.get(cv2.CAP_PROP_FPS))
        finally:
            capture.release()
        if width <= max_width or frame_count <= 0 or fps <= 0:
            return source

        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".video-preview-", dir=destination.parent) as temporary:
            output = Path(temporary) / "preview.mp4"
            command = [
                ffmpeg, "-nostdin", "-v", "error", "-y", "-i", source,
                "-map", "0:v:0", "-an", "-vf", f"scale={max_width}:-2",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
            ]
            process = subprocess.Popen(
                command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            while process.poll() is None:
                if not should_continue():
                    process.terminate()
                    process.wait(timeout=5)
                    return source
                time.sleep(0.2)
            if process.returncode != 0 or not should_continue():
                return source
            if preview_cache_path(source, max_width) != destination:
                return source
            result = cv2.VideoCapture(str(output))
            try:
                valid = result.isOpened() and int(result.get(cv2.CAP_PROP_FRAME_COUNT)) == frame_count
                valid = valid and abs(float(result.get(cv2.CAP_PROP_FPS)) - fps) < 0.01
            finally:
                result.release()
            if not valid:
                return source
            os.replace(output, destination)
            return str(destination)
    except (OSError, ValueError, subprocess.SubprocessError):
        return source
    finally:
        lock.release()
