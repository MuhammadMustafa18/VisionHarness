"""System hardware & runtime compatibility checker for VisionHarness models."""

import importlib.metadata
import importlib.util
import os
import re
import shutil
from typing import Any, Dict, List, Optional

_DATA_DIR = os.getenv("VISIONHARNESS_DATA_DIR", ".")
MODELS_CACHE_DIR = os.getenv("VISIONHARNESS_MODELS_CACHE", os.path.join(_DATA_DIR, "models_cache"))


def _safe_pkg_version(pkg_name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(pkg_name)
    except Exception:
        return None


def _detect_model_tier(filename: str) -> Optional[str]:
    """Infer YOLO size tier (n, s, m, l, x) from weight filename if present."""
    base = os.path.basename(filename or "").lower()
    # Match patterns like yolov8n.pt, yolo11s-seg.pt, yolov8x-worldv2.pt, best_m.pt
    m = re.search(r"yolo(?:v?\d+)?([nsmlx])(?:[._-]|$)", base)
    if m:
        return m.group(1)
    for word, tier in (("nano", "n"), ("small", "s"), ("medium", "m"), ("large", "l"), ("xlarge", "x")):
        if word in base:
            return tier
    return None


def get_system_profile(cache_dir: Optional[str] = None) -> Dict[str, Any]:
    """Inspect local CPU, RAM, GPU/VRAM, disk space, and ML runtime availability."""
    device = "cpu"
    device_name = "CPU"
    vram_total_gb: Optional[float] = None
    vram_free_gb: Optional[float] = None
    torch_version: Optional[str] = None

    try:
        import torch

        torch_version = getattr(torch, "__version__", None)
        if torch.cuda.is_available():
            device = "cuda"
            device_name = torch.cuda.get_device_name(0)
            try:
                free_b, total_b = torch.cuda.mem_get_info(0)
                vram_free_gb = round(free_b / (1024 ** 3), 2)
                vram_total_gb = round(total_b / (1024 ** 3), 2)
            except Exception:
                props = torch.cuda.get_device_properties(0)
                vram_total_gb = round(props.total_memory / (1024 ** 3), 2)
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
            device_name = "Apple Silicon (MPS)"
    except Exception:
        pass

    cpu_cores: Optional[int] = None
    logical_cores: Optional[int] = None
    ram_total_gb: Optional[float] = None
    ram_available_gb: Optional[float] = None
    try:
        import psutil

        cpu_cores = psutil.cpu_count(logical=False)
        logical_cores = psutil.cpu_count(logical=True)
        vm = psutil.virtual_memory()
        ram_total_gb = round(vm.total / (1024 ** 3), 2)
        ram_available_gb = round(vm.available / (1024 ** 3), 2)
    except Exception:
        logical_cores = os.cpu_count()

    target_dir = cache_dir or MODELS_CACHE_DIR
    disk_path = target_dir if os.path.exists(target_dir) else os.path.dirname(os.path.abspath(target_dir))
    disk_free_gb: Optional[float] = None
    try:
        usage = shutil.disk_usage(disk_path)
        disk_free_gb = round(usage.free / (1024 ** 3), 2)
    except Exception:
        pass

    onnxruntime_available = (
        importlib.util.find_spec("onnxruntime") is not None
        or importlib.util.find_spec("onnxruntime_gpu") is not None
    )
    openvino_available = importlib.util.find_spec("openvino") is not None
    tensorrt_available = importlib.util.find_spec("tensorrt") is not None
    ultralytics_version = _safe_pkg_version("ultralytics")

    if device == "cuda" and tensorrt_available:
        recommended_runtime = "tensorrt"
    elif device == "cuda":
        recommended_runtime = "pytorch-cuda"
    elif device == "mps":
        recommended_runtime = "pytorch-mps"
    elif openvino_available:
        recommended_runtime = "openvino"
    elif onnxruntime_available:
        recommended_runtime = "onnx"
    else:
        recommended_runtime = "pytorch"

    # Compute recommended limits based on detected hardware
    if device == "cuda":
        if vram_total_gb is not None and vram_total_gb < 4.5:
            recommended_max_mb = 100.0
            recommended_tiers = ["n", "s"]
        elif vram_total_gb is not None and vram_total_gb < 8.0:
            recommended_max_mb = 150.0
            recommended_tiers = ["n", "s", "m"]
        else:
            recommended_max_mb = 250.0
            recommended_tiers = ["n", "s", "m", "l", "x"]
        typical_fps = 60.0
    elif device == "mps":
        recommended_max_mb = 150.0
        recommended_tiers = ["n", "s", "m"]
        typical_fps = 30.0
    else:
        if ram_available_gb is not None and ram_available_gb < 4.0:
            recommended_max_mb = 60.0
            recommended_tiers = ["n"]
        else:
            recommended_max_mb = 100.0
            recommended_tiers = ["n", "s"]
        if openvino_available:
            typical_fps = 24.0
        elif onnxruntime_available:
            typical_fps = 16.0
        else:
            typical_fps = 12.0

    # Auto-select Lite / Standard / Full hardware profile for zero-config business deployments
    if device in ("cuda", "mps"):
        profile_tier = "full"
        recommended_imgsz = 640
        recommended_stride = 1
        recommend_motion_gate = False
    elif (ram_total_gb is not None and ram_total_gb <= 6.0) or (cpu_cores is not None and cpu_cores <= 4):
        profile_tier = "lite"
        recommended_imgsz = 320
        recommended_stride = 2
        recommend_motion_gate = True
    else:
        profile_tier = "standard"
        recommended_imgsz = 480
        recommended_stride = 2 if not openvino_available else 1
        recommend_motion_gate = True

    return {
        "device": device,
        "device_name": device_name,
        "vram_total_gb": vram_total_gb,
        "vram_free_gb": vram_free_gb,
        "cpu_cores": cpu_cores,
        "logical_cores": logical_cores,
        "ram_total_gb": ram_total_gb,
        "ram_available_gb": ram_available_gb,
        "disk_free_gb": disk_free_gb,
        "typical_fps": typical_fps,
        "torch_version": torch_version,
        "ultralytics_version": ultralytics_version,
        "onnxruntime_available": onnxruntime_available,
        "openvino_available": openvino_available,
        "tensorrt_available": tensorrt_available,
        "recommended_runtime": recommended_runtime,
        "profile_tier": profile_tier,
        "recommended_imgsz": recommended_imgsz,
        "recommended_stride": recommended_stride,
        "recommend_motion_gate": recommend_motion_gate,
        "recommended_max_model_mb": recommended_max_mb,
        "recommended_tiers": recommended_tiers,
    }


def check_model_compatibility(
    filename: str = "",
    size_mb: Optional[float] = None,
    mode: str = "huggingface",
    profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate whether a model file/mode is compatible with the current machine."""
    sys_info = profile or get_system_profile()
    blockers: List[str] = []
    warnings: List[str] = []

    fname_lower = (filename or "").lower()
    device = sys_info.get("device", "cpu")
    ram_avail_gb = sys_info.get("ram_available_gb")
    vram_free_gb = sys_info.get("vram_free_gb")
    disk_free_gb = sys_info.get("disk_free_gb")
    max_rec_mb = float(sys_info.get("recommended_max_model_mb") or 150.0)
    rec_tiers = sys_info.get("recommended_tiers") or ["n", "s"]

    # 1. Runtime package checks
    if not sys_info.get("ultralytics_version"):
        blockers.append("Package 'ultralytics' is not installed in the active Python environment.")

    if fname_lower.endswith(".onnx") and not sys_info.get("onnxruntime_available"):
        blockers.append(
            "ONNX model requires 'onnxruntime' (or 'onnxruntime-gpu'), which is not installed. "
            "Pick a '.pt' weight file instead or install onnxruntime."
        )

    # 2. Disk space check (require at least 2x model size + 0.25 GB headroom)
    if disk_free_gb is not None:
        needed_gb = ((size_mb or 50.0) * 2.0) / 1024.0 + 0.25
        if disk_free_gb < needed_gb:
            blockers.append(
                f"Insufficient free disk space ({disk_free_gb} GB free; need ~{round(needed_gb, 2)} GB)."
            )

    # 3. Memory & model size checks
    if size_mb is not None and size_mb > 0:
        # Rough runtime memory footprint heuristic (~6-8x weight size in RAM/VRAM during inference)
        est_mem_gb = (size_mb * 7.0) / 1024.0
        if ram_avail_gb is not None and ram_avail_gb < max(0.8, est_mem_gb):
            blockers.append(
                f"Model ({round(size_mb, 1)} MB) likely exceeds available system RAM ({ram_avail_gb} GB free)."
            )
        elif device == "cuda" and vram_free_gb is not None and vram_free_gb < est_mem_gb:
            warnings.append(
                f"Model ({round(size_mb, 1)} MB) may exceed free GPU VRAM ({vram_free_gb} GB free) and slow down or OOM."
            )
        elif size_mb > max_rec_mb:
            warnings.append(
                f"Model ({round(size_mb, 1)} MB) is larger than the recommended {int(max_rec_mb)} MB limit for {sys_info.get('device_name')}."
            )

    # 4. Architecture tier & YOLO-World performance advisories
    tier = _detect_model_tier(fname_lower)
    if tier and tier not in rec_tiers:
        warnings.append(
            f"Weight '{os.path.basename(filename)}' appears to be tier '{tier}', which may run slowly on {sys_info.get('device_name')} "
            f"(recommended tiers: {', '.join(rec_tiers)})."
        )

    if mode == "yolo_world" or "world" in fname_lower:
        if device == "cpu":
            warnings.append(
                "YOLO-World open-vocabulary inference on CPU is heavier than standard YOLO (~2-6 FPS). "
                "Consider a specialized nano/small .pt model for higher live FPS."
            )
        if ram_avail_gb is not None and ram_avail_gb < 2.0:
            blockers.append(
                f"YOLO-World requires at least ~2 GB free RAM, but only {ram_avail_gb} GB is available."
            )

    if blockers:
        level = "incompatible"
    elif warnings:
        level = "warning"
    else:
        level = "optimal"

    return {
        "compatible": len(blockers) == 0,
        "level": level,
        "recommended_device": device,
        "blockers": blockers,
        "warnings": warnings,
        "system": {
            "device": device,
            "device_name": sys_info.get("device_name"),
            "vram_free_gb": vram_free_gb,
            "ram_available_gb": ram_avail_gb,
            "disk_free_gb": disk_free_gb,
            "onnxruntime_available": sys_info.get("onnxruntime_available"),
            "openvino_available": sys_info.get("openvino_available"),
            "tensorrt_available": sys_info.get("tensorrt_available"),
            "recommended_runtime": sys_info.get("recommended_runtime"),
            "ultralytics_version": sys_info.get("ultralytics_version"),
            "recommended_max_model_mb": max_rec_mb,
        },
    }
