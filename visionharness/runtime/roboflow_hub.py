"""Roboflow Universe model search, download, and API key management."""

import os
import re
from typing import Any, Dict, List, Optional
import requests

from visionharness.runtime.system_compat import MODELS_CACHE_DIR


def get_roboflow_api_key() -> str:
    key = os.getenv("ROBOFLOW_API_KEY", "").strip()
    if key:
        return key
    if os.path.exists(".env"):
        with open(".env", "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s.startswith("ROBOFLOW_API_KEY="):
                    return s.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def set_roboflow_api_key(api_key: str) -> str:
    cleaned = (api_key or "").strip()
    os.environ["ROBOFLOW_API_KEY"] = cleaned
    lines: List[str] = []
    if os.path.exists(".env"):
        with open(".env", "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
    updated = False
    out_lines: List[str] = []
    for line in lines:
        if line.strip().startswith("ROBOFLOW_API_KEY="):
            if cleaned:
                out_lines.append(f"ROBOFLOW_API_KEY={cleaned}")
            updated = True
        else:
            out_lines.append(line)
    if not updated and cleaned:
        out_lines.append(f"ROBOFLOW_API_KEY={cleaned}")
    with open(".env", "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + ("\n" if out_lines else ""))
    return cleaned


def search_roboflow_models(query: str, limit: int = 8) -> List[Dict[str, Any]]:
    """Search Roboflow Universe for pretrained object detection projects."""
    q = (query or "").strip()
    if not q:
        return []
    try:
        resp = requests.get(
            "https://universe.roboflow.com/search",
            params={"q": q},
            headers={"Accept": "application/json", "User-Agent": "VisionHarness/0.2"},
            timeout=10,
        )
        # Fallback: parse project slugs from Universe HTML if JSON isn't returned
        results: List[Dict[str, Any]] = []
        if resp.ok and "application/json" in (resp.headers.get("Content-Type") or ""):
            data = resp.json()
            for item in (data.get("results") or [])[:limit]:
                results.append(item)
            if results:
                return results
        # Parse /<workspace>/<project> links from Universe page
        matches = re.findall(r'href="/([a-z0-9-]+/[a-z0-9-]+)"', resp.text or "")
        seen = set()
        for slug in matches:
            ws, proj = slug.split("/", 1)
            if ws in ("browse", "search", "login", "pricing", "docs", "blog") or slug in seen:
                continue
            seen.add(slug)
            results.append({
                "slug": slug,
                "workspace": ws,
                "project": proj,
                "url": f"https://universe.roboflow.com/{slug}",
            })
            if len(results) >= limit:
                break
        return results
    except Exception as exc:
        print(f"[Roboflow] search warning: {exc}")
        return []


def download_roboflow_weights(
    workspace: str,
    project: str,
    version: int = 1,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Fetch Roboflow model weights/metadata via Roboflow REST API into models_cache."""
    key = (api_key or "").strip() or get_roboflow_api_key()
    if not key:
        raise ValueError("ROBOFLOW_API_KEY is not set. Add your Private API Key in Settings -> Providers.")

    url = f"https://api.roboflow.com/{workspace}/{project}/{version}"
    resp = requests.get(url, params={"api_key": key}, timeout=20)
    if not resp.ok:
        raise ValueError(f"Roboflow API error ({resp.status_code}): {resp.text[:200]}")

    info = resp.json()
    ver_obj = info.get("version") or info
    model_obj = ver_obj.get("model") or {}
    weights_url = (
        model_obj.get("weightsUrl")
        or model_obj.get("ptUrl")
        or ver_obj.get("weightsUrl")
        or ""
    )
    if not weights_url:
        raise ValueError(
            f"Roboflow project '{workspace}/{project}' v{version} did not expose a direct .pt download URL. "
            "Export YOLOv8/YOLO11 .pt from Roboflow or use Hugging Face."
        )

    os.makedirs(MODELS_CACHE_DIR, exist_ok=True)
    safe_name = f"rf_{workspace}_{project}_v{version}.pt".replace("/", "_")
    dest = os.path.join(MODELS_CACHE_DIR, safe_name)
    r_w = requests.get(weights_url, stream=True, timeout=120)
    r_w.raise_for_status()
    with open(dest, "wb") as f:
        for chunk in r_w.iter_content(chunk_size=65536):
            if chunk:
                f.write(chunk)
    return {
        "path": dest,
        "filename": safe_name,
        "classes": ver_obj.get("classes") or [],
    }
