"""Thread-safe shared YOLO model pool for multi-camera VisionHarness deployments.

Avoids loading duplicate YOLO weight tensors into RAM/VRAM when multiple
`LiveCameraWorker` instances run the same model (e.g. `yolo11n.pt`) across
a multi-camera CCTV wall. Each shared model entry carries its own inference
lock so Ultralytics tracker/predict calls stay thread-safe.
"""

import importlib.util
import os
import threading
from typing import Dict, List, Optional, Tuple
from ultralytics import YOLO


class SharedModelHandle:
    """Wrapper pairing a shared YOLO instance with a dedicated inference lock."""

    def __init__(
        self,
        key: str,
        model_name: str,
        model: YOLO,
        runtime_backend: str = "pytorch",
        infer_device: Optional[str] = None,
    ) -> None:
        self.key = key
        self.model_name = model_name
        self.model = model
        self.runtime_backend = runtime_backend
        self.infer_device = infer_device
        self.infer_lock = threading.Lock()


class ModelPool:
    """Process-wide registry of shared YOLO models."""

    _lock = threading.Lock()
    _models: Dict[str, SharedModelHandle] = {}
    _exporting_status: Optional[Dict[str, str]] = None
    # Only standard COCO base models get INT8 calibration; custom fine-tuned .pt weights stay FP16/FP32
    _COCO_INT8_WHITELIST = frozenset({
        "yolo11n.pt",
        "yolo11s.pt",
        "yolov8n.pt",
        "yolov8s.pt",
        "yolov8m.pt",
        "yolo11m.pt",
    })

    @classmethod
    def _make_key(cls, model_name: str, classes: Optional[List[str]] = None) -> str:
        norm = os.path.normpath(model_name).lower()
        if "world" in norm and classes:
            cls_sig = ",".join(sorted(str(c).strip().lower() for c in classes if str(c).strip()))
            return f"{norm}::world::{cls_sig}"
        return norm

    @classmethod
    def _detect_openvino_device(cls) -> Tuple[str, Optional[str]]:
        """Prefer Intel integrated/discrete GPU ('xpu') when OpenVINO exposes a GPU device."""
        override = os.getenv("VISIONHARNESS_OPENVINO_DEVICE", "auto").strip().lower()
        if override == "cpu":
            return "openvino", None
        if override in ("gpu", "xpu"):
            return "openvino-gpu", "xpu"
        try:
            import openvino as ov
            devs = [str(d).upper() for d in ov.Core().available_devices]
            if any(d.startswith("GPU") for d in devs):
                return "openvino-gpu", "xpu"
        except Exception:
            pass
        return "openvino", None

    @classmethod
    def _resolve_accelerated_model(cls, resolved: str) -> Tuple[str, str, Optional[str]]:
        """Auto-select and cache OpenVINO (Intel GPU/CPU) or ONNX Runtime exports when installed."""
        lower = resolved.lower()
        if lower.endswith("_openvino_model") or os.path.isdir(resolved):
            ov_tag, ov_dev = cls._detect_openvino_device()
            return resolved, ov_tag, ov_dev
        if lower.endswith(".onnx"):
            return resolved, "onnx", None
        if not lower.endswith(".pt") or "world" in lower:
            return resolved, "pytorch", None

        pref = os.getenv("VISIONHARNESS_INFERENCE_BACKEND", "auto").strip().lower()
        if pref in ("pytorch", "pt", "torch"):
            return resolved, "pytorch", None

        try:
            import torch
            if torch.cuda.is_available() and pref == "auto":
                return resolved, "pytorch-cuda", None
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() and pref == "auto":
                return resolved, "pytorch-mps", None
        except Exception:
            pass

        imgsz = int(os.getenv("VISIONHARNESS_LIVE_IMGSZ", "480"))
        stem = resolved[:-3]

        if pref in ("auto", "openvino") and importlib.util.find_spec("openvino") is not None:
            ov_tag, ov_dev = cls._detect_openvino_device()
            base_name = os.path.basename(resolved).lower()
            allow_int8 = (
                base_name in cls._COCO_INT8_WHITELIST
                and os.getenv("VISIONHARNESS_OPENVINO_INT8", "1").strip().lower() in ("1", "true", "yes")
                and importlib.util.find_spec("nncf") is not None
            )
            if allow_int8:
                int8_dir = f"{stem}_int8_openvino_model"
                if os.path.isdir(int8_dir):
                    return int8_dir, f"{ov_tag}-int8", ov_dev
                try:
                    cls._exporting_status = {
                        "model": base_name,
                        "format": "OpenVINO INT8",
                        "message": f"Optimizing {base_name} to OpenVINO INT8 (one-time calibration)...",
                    }
                    print(f"[ModelPool] Exporting COCO model {base_name} to OpenVINO INT8 (imgsz={imgsz})...")
                    exported = YOLO(resolved).export(format="openvino", imgsz=imgsz, int8=True)
                    if exported and os.path.exists(str(exported)):
                        return str(exported), f"{ov_tag}-int8", ov_dev
                except Exception as exc:
                    print(f"[ModelPool] OpenVINO INT8 export failed for {resolved}, falling back to FP16/FP32: {exc}")
                finally:
                    cls._exporting_status = None

            ov_dir = f"{stem}_openvino_model"
            if os.path.isdir(ov_dir):
                return ov_dir, ov_tag, ov_dev
            try:
                cls._exporting_status = {
                    "model": os.path.basename(resolved),
                    "format": "OpenVINO",
                    "message": f"Optimizing {os.path.basename(resolved)} for OpenVINO (one-time)...",
                }
                print(f"[ModelPool] Exporting {os.path.basename(resolved)} to OpenVINO (imgsz={imgsz})...")
                exported = YOLO(resolved).export(format="openvino", imgsz=imgsz)
                if exported and os.path.exists(str(exported)):
                    return str(exported), ov_tag, ov_dev
            except Exception as exc:
                print(f"[ModelPool] OpenVINO export failed for {resolved}, falling back to PyTorch: {exc}")
            finally:
                cls._exporting_status = None

        if pref in ("auto", "onnx") and (
            importlib.util.find_spec("onnxruntime") is not None
            or importlib.util.find_spec("onnxruntime_gpu") is not None
        ):
            onnx_path = f"{stem}.onnx"
            if os.path.isfile(onnx_path):
                return onnx_path, "onnx", None
            try:
                print(f"[ModelPool] Exporting {os.path.basename(resolved)} to ONNX (imgsz={imgsz})...")
                exported = YOLO(resolved).export(format="onnx", imgsz=imgsz)
                if exported and os.path.exists(str(exported)):
                    return str(exported), "onnx", None
            except Exception as exc:
                print(f"[ModelPool] ONNX export failed for {resolved}, falling back to PyTorch: {exc}")

        return resolved, "pytorch", None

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
        elif not os.path.isabs(resolved) and not os.path.exists(resolved):
            from visionharness.runtime.system_compat import MODELS_CACHE_DIR
            cached_candidate = os.path.join(MODELS_CACHE_DIR, resolved)
            if os.path.exists(cached_candidate):
                resolved = cached_candidate

        key = cls._make_key(resolved, classes)
        with cls._lock:
            existing = cls._models.get(key)
            if existing is not None:
                return existing

        # Load outside the global pool lock so other cameras aren't blocked during disk/GPU load
        load_target, runtime_backend, infer_device = cls._resolve_accelerated_model(resolved)
        model = YOLO(load_target)
        if "world" in resolved.lower() and classes:
            try:
                model.set_classes(list(classes))
            except Exception as exc:
                print(f"[ModelPool] YOLO-World set_classes warning for {resolved}: {exc}")

        handle = SharedModelHandle(
            key=key,
            model_name=resolved,
            model=model,
            runtime_backend=runtime_backend,
            infer_device=infer_device,
        )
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
                "runtimes": {os.path.basename(h.model_name): h.runtime_backend for h in cls._models.values()},
                "exporting": cls._exporting_status,
                "count": len(cls._models),
            }

    @classmethod
    def unload(cls, model_name: str) -> int:
        """Evict any pooled entries matching `model_name` (by path or basename) and free memory."""
        import gc
        target_base = os.path.basename(model_name or "").lower()
        target_norm = os.path.normpath(model_name or "").lower()
        removed = 0
        with cls._lock:
            to_del = [
                k for k, h in cls._models.items()
                if os.path.basename(h.model_name).lower() == target_base
                or os.path.normpath(h.model_name).lower() == target_norm
            ]
            for k in to_del:
                cls._models.pop(k, None)
                removed += 1
        if removed:
            gc.collect()
        return removed

    @classmethod
    def clear(cls) -> None:
        with cls._lock:
            cls._models.clear()
