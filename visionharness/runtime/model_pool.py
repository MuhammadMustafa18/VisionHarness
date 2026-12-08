"""Thread-safe shared YOLO model pool for multi-camera VisionHarness deployments.

Avoids loading duplicate YOLO weight tensors into RAM/VRAM when multiple
`LiveCameraWorker` instances run the same model (e.g. `yolo11n.pt`) across
a multi-camera CCTV wall. Each shared model entry carries its own inference
lock so Ultralytics tracker/predict calls stay thread-safe.
"""

import os
import threading
from typing import Dict, List, Optional, Tuple
from ultralytics import YOLO


class SharedModelHandle:
    """Wrapper pairing a shared YOLO instance with a dedicated inference lock."""

    def __init__(self, key: str, model_name: str, model: YOLO) -> None:
        self.key = key
        self.model_name = model_name
        self.model = model
        self.infer_lock = threading.Lock()


class ModelPool:
    """Process-wide registry of shared YOLO models."""

    _lock = threading.Lock()
    _models: Dict[str, SharedModelHandle] = {}

    @classmethod
    def _make_key(cls, model_name: str, classes: Optional[List[str]] = None) -> str:
        norm = os.path.normpath(model_name).lower()
        if "world" in norm and classes:
            cls_sig = ",".join(sorted(str(c).strip().lower() for c in classes if str(c).strip()))
            return f"{norm}::world::{cls_sig}"
        return norm

    @classmethod
    def acquire(
        cls,
        model_name: str,
        classes: Optional[List[str]] = None,
    ) -> SharedModelHandle:
        """Return a shared `SharedModelHandle` for `model_name`, loading it once on first request."""
        resolved = model_name or "yolo11n.pt"
        if resolved == "yolo11n.pt" and not os.path.exists(resolved) and os.path.exists("yolov8n.pt"):
            resolved = "yolov8n.pt"

        key = cls._make_key(resolved, classes)
        with cls._lock:
            existing = cls._models.get(key)
            if existing is not None:
                return existing

        # Load outside the global pool lock so other cameras aren't blocked during disk/GPU load
        model = YOLO(resolved)
        if "world" in resolved.lower() and classes:
            try:
                model.set_classes(list(classes))
            except Exception as exc:
                print(f"[ModelPool] YOLO-World set_classes warning for {resolved}: {exc}")

        handle = SharedModelHandle(key=key, model_name=resolved, model=model)
        with cls._lock:
            existing = cls._models.get(key)
            if existing is not None:
                return existing
            cls._models[key] = handle
            return handle

    @classmethod
    def stats(cls) -> Dict[str, object]:
        with cls._lock:
            return {
                "loaded_models": [h.model_name for h in cls._models.values()],
                "count": len(cls._models),
            }

    @classmethod
    def clear(cls) -> None:
        with cls._lock:
            cls._models.clear()
