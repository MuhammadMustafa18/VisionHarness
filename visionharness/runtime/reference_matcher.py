"""Lightweight visual reference-image matcher (Appearance Re-ID & Face matching).

Runs at most once per unique ByteTrack ID so live stream FPS stays unaffected.
"""

import json
import os
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

_DATA_DIR = os.getenv("VISIONHARNESS_DATA_DIR", ".")
REFERENCES_DIR = os.path.join(_DATA_DIR, "references")
os.makedirs(REFERENCES_DIR, exist_ok=True)

_FACE_CASCADE: Any = None
_FACE_LOCK = threading.Lock()


def _get_face_cascade():
    global _FACE_CASCADE
    if _FACE_CASCADE is not None:
        return _FACE_CASCADE
    with _FACE_LOCK:
        if _FACE_CASCADE is not None:
            return _FACE_CASCADE
        cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if os.path.exists(cascade_path):
            _FACE_CASCADE = cv2.CascadeClassifier(cascade_path)
    return _FACE_CASCADE


def _detect_largest_face(bgr: np.ndarray) -> Optional[np.ndarray]:
    """Detect and return the largest face crop, or None if no face >= 24px is found."""
    if bgr is None or bgr.size == 0:
        return None
    cascade = _get_face_cascade()
    if cascade is None:
        return None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(24, 24))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    return bgr[y : y + h, x : x + w]


def _compute_appearance_embedding(bgr: np.ndarray) -> np.ndarray:
    """Compute a fast, L2-normalized spatial HSV + gradient appearance vector (~0.3ms)."""
    resized = cv2.resize(bgr, (64, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    # Split into 3 horizontal strips (head/roof, torso/body, legs/wheels) for spatial awareness
    strips = [hsv[0:42, :], hsv[42:86, :], hsv[86:128, :]]
    parts = []
    for strip in strips:
        hist = cv2.calcHist([strip], [0, 1], None, [12, 8], [0, 180, 0, 256]).flatten()
        hist = hist / (np.linalg.norm(hist) + 1e-6)
        parts.append(hist)
    # Add coarse grayscale gradient/structure signature
    gray = cv2.resize(cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY), (16, 32)).astype(np.float32).flatten()
    gray = (gray - gray.mean()) / (gray.std() + 1e-6)
    parts.append(gray * 0.25)
    vec = np.concatenate(parts).astype(np.float32)
    return vec / (np.linalg.norm(vec) + 1e-6)


def _compute_face_embedding(bgr: np.ndarray) -> Optional[np.ndarray]:
    """Compute an L2-normalized aligned face descriptor (or None if no face detected)."""
    face_crop = _detect_largest_face(bgr)
    if face_crop is None:
        return None
    gray = cv2.cvtColor(cv2.resize(face_crop, (48, 48)), cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    # Center-weighted normalized pixel + Sobel gradient vector
    gx = cv2.Sobel(clahe, cv2.CV_32F, 1, 0, ksize=3).flatten()
    gy = cv2.Sobel(clahe, cv2.CV_32F, 0, 1, ksize=3).flatten()
    px = clahe.astype(np.float32).flatten()
    px = (px - px.mean()) / (px.std() + 1e-6)
    vec = np.concatenate([px * 0.5, gx / (np.linalg.norm(gx) + 1e-6), gy / (np.linalg.norm(gy) + 1e-6)])
    return (vec / (np.linalg.norm(vec) + 1e-6)).astype(np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def save_reference(
    name: str,
    image_bytes: bytes,
    mode: str = "appearance",
    classes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Persist a reference photo + precomputed embedding to disk."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode uploaded reference image.")

    clean_mode = "face" if str(mode).strip().lower() == "face" else "appearance"
    emb = _compute_face_embedding(img) if clean_mode == "face" else _compute_appearance_embedding(img)
    if emb is None:
        raise ValueError("No clear face detected in the uploaded photo. Use a front-facing photo or switch mode to 'appearance'.")

    ref_id = f"ref_{uuid.uuid4().hex[:8]}"
    img_path = os.path.join(REFERENCES_DIR, f"{ref_id}.jpg")
    emb_path = os.path.join(REFERENCES_DIR, f"{ref_id}.npy")
    meta_path = os.path.join(REFERENCES_DIR, f"{ref_id}.json")

    cv2.imwrite(img_path, img)
    np.save(emb_path, emb)
    meta = {
        "ref_id": ref_id,
        "name": (name or ref_id).strip(),
        "mode": clean_mode,
        "classes": [str(c).strip().lower() for c in (classes or ["person"]) if str(c).strip()],
        "image_path": img_path,
        "image_url": f"/output/references/{ref_id}.jpg",
        "created_at": time.time(),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def list_references() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not os.path.isdir(REFERENCES_DIR):
        return items
    for fname in sorted(os.listdir(REFERENCES_DIR), reverse=True):
        if fname.endswith(".json"):
            try:
                with open(os.path.join(REFERENCES_DIR, fname), "r", encoding="utf-8") as f:
                    items.append(json.load(f))
            except Exception:
                pass
    return items


def delete_reference(ref_id: str) -> bool:
    safe = os.path.basename(ref_id or "").strip()
    removed = False
    for ext in (".jpg", ".npy", ".json"):
        p = os.path.join(REFERENCES_DIR, f"{safe}{ext}")
        if os.path.isfile(p):
            os.remove(p)
            removed = True
    return removed


def load_reference_embedding(ref_id: str) -> Tuple[Optional[Dict[str, Any]], Optional[np.ndarray]]:
    safe = os.path.basename(ref_id or "").strip()
    meta_path = os.path.join(REFERENCES_DIR, f"{safe}.json")
    emb_path = os.path.join(REFERENCES_DIR, f"{safe}.npy")
    if not (os.path.isfile(meta_path) and os.path.isfile(emb_path)):
        return None, None
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        emb = np.load(emb_path)
        return meta, emb
    except Exception:
        return None, None


def match_crop(
    frame: np.ndarray,
    xyxy: Sequence[float],
    ref_meta: Dict[str, Any],
    ref_emb: np.ndarray,
    threshold: Optional[float] = None,
) -> Tuple[bool, float]:
    """Compare a detected bounding-box crop against a saved reference embedding."""
    if frame is None or len(xyxy) < 4 or ref_emb is None:
        return False, 0.0
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(max(0, v)) for v in xyxy[:4]]
    x2 = min(w, x2)
    y2 = min(h, y2)
    if x2 <= x1 + 8 or y2 <= y1 + 8:
        return False, 0.0
    crop = frame[y1:y2, x1:x2]
    mode = ref_meta.get("mode", "appearance")
    if mode == "face":
        # Focus on upper 55% of person box for faster/cleaner face detection
        upper = crop[0 : max(24, int(crop.shape[0] * 0.55)), :]
        cand = _compute_face_embedding(upper)
        if cand is None:
            return False, 0.0
        default_thr = 0.52
    else:
        cand = _compute_appearance_embedding(crop)
        default_thr = 0.62
    score = cosine_similarity(cand, ref_emb)
    thr = float(threshold) if threshold is not None else default_thr
    return score >= thr, round(score, 3)
