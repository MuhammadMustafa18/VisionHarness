"""Thread-safe shared YOLO model pool for multi-camera VisionHarness deployments.

Avoids loading duplicate YOLO weight tensors into RAM/VRAM when multiple
`LiveCameraWorker` instances run the same model (e.g. `yolo11n.pt`) across
a multi-camera CCTV wall. Each shared model entry carries its own inference
lock so Ultralytics tracker/predict calls stay thread-safe.
"""

import importlib.util
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml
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
        fixed_imgsz: Optional[int] = None,
    ) -> None:
        self.key = key
        self.model_name = model_name
        self.model = model
        self.runtime_backend = runtime_backend
        self.infer_device = infer_device
        self.fixed_imgsz = fixed_imgsz
        self.is_ready = False
        self.infer_lock = threading.Lock()


class ModelPool:
    """Process-wide registry of shared YOLO models."""

    _lock = threading.Lock()
    _models: Dict[str, SharedModelHandle] = {}
    _load_locks: Dict[str, threading.Lock] = {}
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
        norm = os.path.normcase(os.path.abspath(model_name))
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
    def _fixed_input_size(cls, artifact: str) -> Optional[int]:
        path = Path(artifact)
        try:
            if path.is_dir() and path.name.endswith("_openvino_model"):
                metadata = yaml.safe_load((path / "metadata.yaml").read_text(encoding="utf-8")) or {}
                if not (metadata.get("args") or {}).get("dynamic", False):
                    size = metadata.get("imgsz")
                    if isinstance(size, (list, tuple)) and len(size) == 2:
                        return max(int(dimension) for dimension in size)
            if path.suffix.lower() == ".onnx" and importlib.util.find_spec("onnx") is not None:
                import onnx

                graph = onnx.load(str(path), load_external_data=False).graph
                shape = graph.input[0].type.tensor_type.shape.dim
                if len(shape) == 4 and all(dimension.dim_value > 0 for dimension in shape[-2:]):
                    return max(dimension.dim_value for dimension in shape[-2:])
        except Exception:
            return None
        return None

    @staticmethod
    def _export_variant(weights: str, destination: Path, format_name: str, imgsz: int, **kwargs) -> str:
        source = Path(weights)
        if not source.is_file():
            source = Path(YOLO(weights).ckpt_path)

        with tempfile.TemporaryDirectory(prefix=".vh-export-", dir=destination.parent) as temporary:
            staged_weights = Path(temporary) / source.name
            shutil.copyfile(source, staged_weights)
            exported = Path(YOLO(str(staged_weights)).export(format=format_name, imgsz=imgsz, dynamic=False, **kwargs))
            if not exported.exists():
                raise FileNotFoundError(f"Export did not produce {exported}")
            exported.replace(destination)
        return str(destination)

    @classmethod
    def _resolve_accelerated_model(cls, resolved: str, imgsz: int) -> Tuple[str, str, Optional[str]]:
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
                int8_variant = Path(f"{stem}_{imgsz}_int8_openvino_model")
                for candidate in (str(int8_variant), int8_dir):
                    if cls._fixed_input_size(candidate) == imgsz:
                        return candidate, f"{ov_tag}-int8", ov_dev
                try:
                    cls._exporting_status = {
                        "model": base_name,
                        "format": "OpenVINO INT8",
                        "message": f"Optimizing {base_name} at {imgsz}px (one-time INT8 calibration)...",
                    }
                    print(f"[ModelPool] Exporting COCO model {base_name} to OpenVINO INT8 (imgsz={imgsz})...")
                    exported = cls._export_variant(resolved, int8_variant, "openvino", imgsz, int8=True)
                    return exported, f"{ov_tag}-int8", ov_dev
                except Exception as exc:
                    print(f"[ModelPool] OpenVINO INT8 export failed for {resolved}, falling back to FP16/FP32: {exc}")
                finally:
                    cls._exporting_status = None

            ov_dir = f"{stem}_openvino_model"
            ov_variant = Path(f"{stem}_{imgsz}_openvino_model")
            for candidate in (str(ov_variant), ov_dir):
                if cls._fixed_input_size(candidate) == imgsz:
                    return candidate, ov_tag, ov_dev
            try:
                cls._exporting_status = {
                    "model": os.path.basename(resolved),
                    "format": "OpenVINO",
                    "message": f"Optimizing {os.path.basename(resolved)} at {imgsz}px for OpenVINO (one-time)...",
                }
                print(f"[ModelPool] Exporting {os.path.basename(resolved)} to OpenVINO (imgsz={imgsz})...")
                exported = cls._export_variant(resolved, ov_variant, "openvino", imgsz)
                return exported, ov_tag, ov_dev
            except Exception as exc:
                print(f"[ModelPool] OpenVINO export failed for {resolved}, falling back to PyTorch: {exc}")
            finally:
                cls._exporting_status = None

        if pref in ("auto", "onnx") and (
            importlib.util.find_spec("onnxruntime") is not None
            or importlib.util.find_spec("onnxruntime_gpu") is not None
        ):
            onnx_path = f"{stem}.onnx"
            onnx_variant = Path(f"{stem}_{imgsz}.onnx")
            for candidate in (str(onnx_variant), onnx_path):
                if cls._fixed_input_size(candidate) == imgsz:
                    return candidate, "onnx", None
            try:
                print(f"[ModelPool] Exporting {os.path.basename(resolved)} to ONNX (imgsz={imgsz})...")
                exported = cls._export_variant(resolved, onnx_variant, "onnx", imgsz)
                return exported, "onnx", None
            except Exception as exc:
                print(f"[ModelPool] ONNX export failed for {resolved}, falling back to PyTorch: {exc}")

        return resolved, "pytorch", None

    @classmethod
    def acquire(
        cls,
        model_name: str,
        classes: Optional[List[str]] = None,
        imgsz: Optional[int] = None,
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

        imgsz = imgsz or int(os.getenv("VISIONHARNESS_LIVE_IMGSZ", "480"))
        base_key = cls._make_key(resolved, classes)
        variant_key = f"{base_key}::imgsz::{imgsz}"
        with cls._lock:
            existing = cls._models.get(variant_key) or cls._models.get(base_key)
            if existing is not None:
                return existing
            load_lock = cls._load_locks.setdefault(base_key, threading.Lock())

        with load_lock:
            with cls._lock:
                existing = cls._models.get(variant_key) or cls._models.get(base_key)
                if existing is not None:
                    return existing

            load_target, runtime_backend, infer_device = cls._resolve_accelerated_model(resolved, imgsz)
            key = variant_key if load_target != resolved else base_key
            fixed_imgsz = cls._fixed_input_size(load_target)
            if fixed_imgsz is None and load_target != resolved:
                fixed_imgsz = imgsz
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
                fixed_imgsz=fixed_imgsz,
            )
            with cls._lock:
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
