"""Lightweight ONNX-based OCR crop reader (RapidOCR) for license plates, signs, and labels."""

import threading
from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np

_OCR_LOCK = threading.Lock()
_OCR_ENGINE: Any = None
_OCR_INIT_FAILED = False


def _get_engine():
    global _OCR_ENGINE, _OCR_INIT_FAILED
    if _OCR_ENGINE is not None:
        return _OCR_ENGINE
    if _OCR_INIT_FAILED:
        return None
    with _OCR_LOCK:
        if _OCR_ENGINE is not None:
            return _OCR_ENGINE
        try:
            from rapidocr_onnxruntime import RapidOCR

            _OCR_ENGINE = RapidOCR()
            return _OCR_ENGINE
        except Exception as exc:
            _OCR_INIT_FAILED = True
            print(f"[OCR] rapidocr-onnxruntime unavailable: {exc}")
            return None


def is_ocr_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("rapidocr_onnxruntime") is not None


def crop_box(
    frame: np.ndarray,
    xyxy: Sequence[float],
    pad_ratio: float = 0.08,
) -> Optional[np.ndarray]:
    """Safely crop a bounding box [x1, y1, x2, y2] with slight padding."""
    if frame is None or len(xyxy) < 4:
        return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in xyxy[:4]]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = bw * pad_ratio
    py = bh * pad_ratio
    ix1 = max(0, int(x1 - px))
    iy1 = max(0, int(y1 - py))
    ix2 = min(w, int(x2 + px))
    iy2 = min(h, int(y2 + py))
    if ix2 <= ix1 + 4 or iy2 <= iy1 + 4:
        return None
    return frame[iy1:iy2, ix1:ix2]


def read_text(image: np.ndarray, min_conf: float = 0.45) -> Dict[str, Any]:
    """Run RapidOCR on a BGR numpy image/crop and return concatenated text + avg confidence."""
    if image is None or image.size == 0:
        return {"text": "", "confidence": 0.0, "lines": []}
    engine = _get_engine()
    if engine is None:
        return {"text": "", "confidence": 0.0, "lines": []}
    try:
        result, _ = engine(image)
        if not result:
            return {"text": "", "confidence": 0.0, "lines": []}
        lines = []
        confs = []
        for item in result:
            # item = [box, text, score]
            if len(item) >= 3:
                txt = str(item[1] or "").strip()
                score = float(item[2] or 0.0)
                if txt and score >= min_conf:
                    lines.append(txt)
                    confs.append(score)
        joined = " ".join(lines).strip()
        avg_conf = round(sum(confs) / len(confs), 3) if confs else 0.0
        return {"text": joined, "confidence": avg_conf, "lines": lines}
    except Exception as exc:
        print(f"[OCR] inference warning: {exc}")
        return {"text": "", "confidence": 0.0, "lines": []}


def read_crop_text(
    frame: np.ndarray,
    xyxy: Sequence[float],
    min_conf: float = 0.45,
) -> Tuple[str, float]:
    """Crop `xyxy` from `frame` and return `(text, confidence)`."""
    crop = crop_box(frame, xyxy)
    if crop is None:
        return "", 0.0
    res = read_text(crop, min_conf=min_conf)
    return str(res.get("text") or ""), float(res.get("confidence") or 0.0)
