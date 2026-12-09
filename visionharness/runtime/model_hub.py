"""Hugging Face Hub YOLO model discovery, filtering, and safe local caching."""

import os
import re
import threading
import time
from typing import Any, Dict, List, Optional

import requests

from visionharness.runtime.system_compat import (
    MODELS_CACHE_DIR,
    check_model_compatibility,
    get_system_profile,
)

HF_API_URL = "https://huggingface.co/api/models"


def _pick_best_weight_file(filenames: List[str]) -> Optional[str]:
    """Choose the best lightweight Ultralytics YOLO weight file (.pt preferred over .onnx)."""
    pt_files = [f for f in filenames if f.lower().endswith(".pt")]
    onnx_files = [f for f in filenames if f.lower().endswith(".onnx")]
    candidates = pt_files or onnx_files
    if not candidates:
        return None
    for preferred in ("best.pt", "model.pt", "weights/best.pt"):
        for c in candidates:
            if c.lower() == preferred or c.lower().endswith("/" + preferred):
                return c
    # Prefer nano/small weights if multiple exist
    for size_hint in ("n.pt", "s.pt", "nano", "small"):
        for c in candidates:
            if size_hint in c.lower():
                return c
    return candidates[0]


def search_hf_yolo_models(query: str, limit: int = 6) -> Dict[str, Any]:
    """Search Hugging Face Hub for proven Ultralytics YOLO .pt/.onnx models sorted by downloads."""
    q = (query or "yolo").strip()
    search_q = q if "yolo" in q.lower() else f"yolo {q}"
    try:
        resp = requests.get(
            HF_API_URL,
            params={
                "search": search_q,
                "sort": "downloads",
                "direction": "-1",
                "limit": 25,
                "full": "true",
            },
            timeout=12,
        )
        resp.raise_for_status()
        items = resp.json()
    except Exception as exc:
        return {"status": "error", "error": f"Hugging Face Hub search failed: {exc}", "models": []}

    sys_profile = get_system_profile(MODELS_CACHE_DIR)
    results: List[Dict[str, Any]] = []
    for m in items if isinstance(items, list) else []:
        siblings = m.get("siblings") or []
        weight_files = [
            s.get("rfilename")
            for s in siblings
            if isinstance(s, dict) and str(s.get("rfilename") or "").lower().endswith((".pt", ".onnx"))
        ]
        if not weight_files:
            continue
        repo_id = m.get("id") or m.get("modelId") or ""
        recommended = _pick_best_weight_file(weight_files)
        compat = check_model_compatibility(
            filename=recommended or "",
            mode="huggingface",
            profile=sys_profile,
        )
        results.append(
            {
                "repo_id": repo_id,
                "downloads": int(m.get("downloads") or 0),
                "likes": int(m.get("likes") or 0),
                "recommended_file": recommended,
                "weight_files": weight_files[:5],
                "tags": (m.get("tags") or [])[:6],
                "url": f"https://huggingface.co/{repo_id}",
                "compatibility": {
                    "compatible": compat["compatible"],
                    "level": compat["level"],
                    "warnings": compat["warnings"],
                    "blockers": compat["blockers"],
                },
            }
        )
        if len(results) >= max(1, min(int(limit), 15)):
            break

    return {
        "status": "success",
        "query": search_q,
        "count": len(results),
        "system_profile": sys_profile,
        "models": results,
    }


def download_hf_model(
    repo_id: str,
    filename: Optional[str] = None,
    max_mb: Optional[float] = None,
) -> Dict[str, Any]:
    """Safely download a lightweight YOLO .pt/.onnx weight file from Hugging Face into models_cache."""
    repo = (repo_id or "").strip()
    if not repo or "/" not in repo:
        return {"status": "error", "error": "repo_id must be in 'owner/repo' format."}

    sys_profile = get_system_profile(MODELS_CACHE_DIR)
    effective_max_mb = float(max_mb if max_mb is not None else sys_profile.get("recommended_max_model_mb") or 150.0)

    target_file = (filename or "").strip()
    if not target_file:
        try:
            meta = requests.get(f"{HF_API_URL}/{repo}", timeout=12)
            meta.raise_for_status()
            siblings = meta.json().get("siblings") or []
            weights = [
                s.get("rfilename")
                for s in siblings
                if isinstance(s, dict) and str(s.get("rfilename") or "").lower().endswith((".pt", ".onnx"))
            ]
            target_file = _pick_best_weight_file(weights) or ""
        except Exception as exc:
            return {"status": "error", "error": f"Failed to inspect repo '{repo}': {exc}"}

    if not target_file or not target_file.lower().endswith((".pt", ".onnx")):
        return {"status": "error", "error": f"No .pt or .onnx weight file found in '{repo}'."}

    # Pre-download compatibility gate (runtime packages, disk space, format)
    pre_compat = check_model_compatibility(
        filename=target_file,
        mode="huggingface",
        profile=sys_profile,
    )
    if not pre_compat["compatible"]:
        return {
            "status": "incompatible",
            "repo_id": repo,
            "filename": target_file,
            "error": "; ".join(pre_compat["blockers"]),
            "compatibility": pre_compat,
        }

    os.makedirs(MODELS_CACHE_DIR, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", f"{repo}__{target_file}")
    local_path = os.path.join(MODELS_CACHE_DIR, safe_name)

    if os.path.exists(local_path) and os.path.getsize(local_path) > 1024:
        cached_mb = round(os.path.getsize(local_path) / (1024 * 1024), 2)
        cached_compat = check_model_compatibility(
            filename=target_file,
            size_mb=cached_mb,
            mode="huggingface",
            profile=sys_profile,
        )
        if not cached_compat["compatible"]:
            return {
                "status": "incompatible",
                "repo_id": repo,
                "filename": target_file,
                "local_path": local_path,
                "size_mb": cached_mb,
                "error": "; ".join(cached_compat["blockers"]),
                "compatibility": cached_compat,
            }
        return {
            "status": "cached",
            "repo_id": repo,
            "filename": target_file,
            "local_path": local_path,
            "size_mb": cached_mb,
            "compatibility": cached_compat,
        }

    download_url = f"https://huggingface.co/{repo}/resolve/main/{target_file}"
    max_bytes = int(effective_max_mb * 1024 * 1024)
    tmp_path = local_path + ".part"

    try:
        with requests.get(download_url, stream=True, timeout=(10, 120)) as resp:
            resp.raise_for_status()
            content_len = int(resp.headers.get("content-length") or 0)
            if content_len > 0:
                size_mb_hdr = round(content_len / (1024 * 1024), 2)
                hdr_compat = check_model_compatibility(
                    filename=target_file,
                    size_mb=size_mb_hdr,
                    mode="huggingface",
                    profile=sys_profile,
                )
                if not hdr_compat["compatible"]:
                    return {
                        "status": "incompatible",
                        "repo_id": repo,
                        "filename": target_file,
                        "size_mb": size_mb_hdr,
                        "error": "; ".join(hdr_compat["blockers"]),
                        "compatibility": hdr_compat,
                    }
            if content_len > max_bytes:
                return {
                    "status": "error",
                    "error": f"Model '{target_file}' is {round(content_len / (1024 * 1024), 1)} MB, exceeding the {effective_max_mb} MB limit for your hardware ({sys_profile.get('device_name')}).",
                    "compatibility": pre_compat,
                }
            written = 0
            with open(tmp_path, "wb") as f_out:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if not chunk:
                        continue
                    written += len(chunk)
                    if written > max_bytes:
                        f_out.close()
                        if os.path.exists(tmp_path):
                            os.remove(tmp_path)
                        return {
                            "status": "error",
                            "error": f"Download aborted: exceeded {effective_max_mb} MB hardware safety limit.",
                            "compatibility": pre_compat,
                        }
                    f_out.write(chunk)
        os.replace(tmp_path, local_path)
    except Exception as exc:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
        return {"status": "error", "error": f"Failed to download '{download_url}': {exc}"}

    final_mb = round(os.path.getsize(local_path) / (1024 * 1024), 2)
    final_compat = check_model_compatibility(
        filename=target_file,
        size_mb=final_mb,
        mode="huggingface",
        profile=sys_profile,
    )
    return {
        "status": "downloaded",
        "repo_id": repo,
        "filename": target_file,
        "local_path": local_path,
        "size_mb": final_mb,
        "compatibility": final_compat,
    }


def list_cached_models() -> List[Dict[str, Any]]:
    """List cached .pt/.onnx weights inside models_cache."""
    if not os.path.isdir(MODELS_CACHE_DIR):
        return []
    out: List[Dict[str, Any]] = []
    for fname in sorted(os.listdir(MODELS_CACHE_DIR)):
        if fname.lower().endswith((".pt", ".onnx")):
            full = os.path.join(MODELS_CACHE_DIR, fname)
            out.append(
                {
                    "filename": fname,
                    "local_path": full,
                    "size_mb": round(os.path.getsize(full) / (1024 * 1024), 2),
                }
            )
    return out


_DOWNLOAD_LOCK = threading.Lock()
_MODEL_DOWNLOAD_STATUS: Dict[str, Dict[str, Any]] = {}


def set_download_status(model_id: str, status: str, message: str = "", progress_pct: int = 0) -> None:
    with _DOWNLOAD_LOCK:
        _MODEL_DOWNLOAD_STATUS[model_id] = {
            "model": model_id,
            "status": status,
            "message": message,
            "progress_pct": progress_pct,
            "updated_at": time.time(),
        }


def get_download_status() -> Dict[str, Dict[str, Any]]:
    """Return active or recently completed model downloads (last 60s)."""
    now = time.time()
    with _DOWNLOAD_LOCK:
        stale = [
            k for k, v in _MODEL_DOWNLOAD_STATUS.items()
            if v.get("status") != "downloading" and now - float(v.get("updated_at") or 0) > 60
        ]
        for k in stale:
            _MODEL_DOWNLOAD_STATUS.pop(k, None)
        return {k: dict(v) for k, v in _MODEL_DOWNLOAD_STATUS.items()}


def download_ultralytics_model(model_name: str) -> Dict[str, Any]:
    """Download an official Ultralytics .pt/.onnx model into MODELS_CACHE_DIR with status tracking."""
    safe_name = os.path.basename((model_name or "").strip())
    if not safe_name or not safe_name.lower().endswith((".pt", ".onnx")):
        return {"status": "error", "error": "Invalid model filename."}

    os.makedirs(MODELS_CACHE_DIR, exist_ok=True)
    target_path = os.path.join(MODELS_CACHE_DIR, safe_name)
    if os.path.isfile(target_path):
        size_mb = round(os.path.getsize(target_path) / (1024 * 1024), 2)
        return {"status": "already_downloaded", "model": safe_name, "local_path": os.path.abspath(target_path), "disk_mb": size_mb}

    set_download_status(safe_name, "downloading", f"Downloading {safe_name}...", 25)
    try:
        from ultralytics import YOLO
        YOLO(target_path)
    except Exception as exc:
        set_download_status(safe_name, "error", f"Failed: {exc}", 0)
        return {"status": "error", "model": safe_name, "error": f"Failed to download {safe_name}: {exc}"}

    size_mb = round(os.path.getsize(target_path) / (1024 * 1024), 2) if os.path.exists(target_path) else 0.0
    set_download_status(safe_name, "completed", f"{safe_name} ready ({size_mb} MB)", 100)
    return {
        "status": "downloaded",
        "model": safe_name,
        "local_path": os.path.abspath(target_path),
        "disk_mb": size_mb,
    }
