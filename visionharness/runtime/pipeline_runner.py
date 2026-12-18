"""Composable n8n-style event pipeline runner for VisionHarness.

Executes an arbitrary sequence of filter/enrich/action nodes on a frozen
detection snapshot & crop in a background thread — zero impact on live FPS.

Supported node types:
  - vlm_verify      : {type, prompt, use_crop?}
  - crop_detect     : {type, model, target_class?, conf?, require_match?}
  - ocr_read        : {type, min_conf?, exclude?, include?}
  - reference_match : {type, reference_id, threshold?}
  - update_card     : {type, id?, title, value_template?, status?, subtitle?}
"""

from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np


def _safe_crop(frame: np.ndarray, xyxy: Optional[List[float]]) -> np.ndarray:
    if frame is None or not xyxy or len(xyxy) < 4:
        return frame
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(max(0, float(v))) for v in xyxy[:4]]
    x2 = min(w, x2)
    y2 = min(h, y2)
    if x2 <= x1 + 6 or y2 <= y1 + 6:
        return frame
    return frame[y1:y2, x1:x2]


def run_event_pipeline(
    steps: List[Dict[str, Any]],
    frame: np.ndarray,
    box_xyxy: Optional[List[float]] = None,
    rule_label: str = "Alert",
    detected_classes: Optional[List[str]] = None,
    count: int = 1,
    card_callback=None,
) -> Tuple[bool, Dict[str, Any]]:
    """Run composable steps sequentially on a frozen event frame/crop.

    Returns (passed, ctx) where `passed` is True only if all gating steps succeed.
    """
    ctx: Dict[str, Any] = {
        "frame": frame,
        "crop": _safe_crop(frame, box_xyxy),
        "box_xyxy": box_xyxy,
        "rule_label": rule_label,
        "detected_classes": list(detected_classes or []),
        "count": count,
        "ocr_text": "",
        "vlm_reason": "",
        "ref_name": "",
        "ref_score": 0.0,
        "trace": [],
    }

    for idx, step in enumerate(steps or []):
        if not isinstance(step, dict):
            continue
        stype = str(step.get("type") or "").strip().lower()

        if stype == "vlm_verify":
            from visionharness.runtime.vlm_verifier import verify_alert_frame

            prompt = str(step.get("prompt") or "").strip()
            if not prompt:
                continue
            target_img = ctx["crop"] if step.get("use_crop") else ctx["frame"]
            _, jpg = cv2.imencode(".jpg", target_img, [cv2.IMWRITE_JPEG_QUALITY, 82])
            verdict = verify_alert_frame(jpg.tobytes(), prompt)
            ok = bool(verdict.get("confirmed", True))
            ctx["vlm_reason"] = str(verdict.get("reason") or "")
            ctx["trace"].append({"step": idx, "type": stype, "passed": ok, "reason": ctx["vlm_reason"]})
            if not ok:
                return False, ctx

        elif stype == "crop_detect":
            from visionharness.runtime.model_pool import ModelPool

            model_name = str(step.get("model") or "yolo11n.pt").strip()
            target_cls = str(step.get("target_class") or "").strip().lower()
            conf = float(step.get("conf") or 0.25)
            require_match = bool(step.get("require_match", True))

            try:
                handle = ModelPool.acquire(model_name)
                pred_kwargs: Dict[str, Any] = {"conf": conf, "verbose": False}
                if handle.infer_device:
                    pred_kwargs["device"] = handle.infer_device
                with handle.infer_lock:
                    res = handle.model.predict(ctx["crop"], **pred_kwargs)[0]
                boxes = res.boxes
                best_xyxy = None
                best_conf = -1.0
                if boxes is not None and len(boxes) > 0:
                    for b in boxes:
                        cid = int(b.cls[0])
                        bconf = float(b.conf[0])
                        cname = str(handle.model.names.get(cid, "")).lower()
                        if target_cls and cname != target_cls:
                            continue
                        if bconf > best_conf:
                            best_conf = bconf
                            best_xyxy = [float(v) for v in b.xyxy[0].tolist()]
                if best_xyxy is not None:
                    ctx["crop"] = _safe_crop(ctx["crop"], best_xyxy)
                    ctx["trace"].append({"step": idx, "type": stype, "passed": True, "conf": round(best_conf, 3)})
                else:
                    ctx["trace"].append({"step": idx, "type": stype, "passed": not require_match, "reason": "no_match"})
                    if require_match:
                        return False, ctx
            except Exception as exc:
                ctx["trace"].append({"step": idx, "type": stype, "passed": not require_match, "error": str(exc)})
                if require_match:
                    return False, ctx

        elif stype == "ocr_read":
            from visionharness.runtime.ocr_reader import is_ocr_available, read_text

            if not is_ocr_available():
                ctx["trace"].append({"step": idx, "type": stype, "passed": True, "warning": "ocr_unavailable"})
                continue
            min_conf = float(step.get("min_conf") or 0.45)
            res = read_text(ctx["crop"], min_conf=min_conf)
            txt = str(res.get("text") or "").strip()
            norm = txt.upper()
            ctx["ocr_text"] = txt

            excl = [str(x).strip().upper() for x in (step.get("exclude") or []) if str(x).strip()]
            incl = [str(x).strip().upper() for x in (step.get("include") or []) if str(x).strip()]
            passed = True
            if excl and norm and any(ex in norm for ex in excl):
                passed = False
            elif incl and (not norm or not any(inc in norm for inc in incl)):
                passed = False
            ctx["trace"].append({"step": idx, "type": stype, "passed": passed, "text": txt})
            if not passed:
                return False, ctx

        elif stype == "reference_match":
            from visionharness.runtime.reference_matcher import load_reference_embedding, match_crop

            ref_id = str(step.get("reference_id") or "").strip()
            thr = step.get("threshold")
            meta, emb = load_reference_embedding(ref_id)
            if meta is None or emb is None:
                ctx["trace"].append({"step": idx, "type": stype, "passed": False, "error": f"reference '{ref_id}' not found"})
                return False, ctx
            h, w = ctx["crop"].shape[:2]
            ok, score = match_crop(ctx["crop"], [0, 0, w, h], meta, emb, threshold=thr)
            ctx["ref_name"] = str(meta.get("name") or ref_id)
            ctx["ref_score"] = score
            ctx["trace"].append({"step": idx, "type": stype, "passed": ok, "score": score})
            if not ok:
                return False, ctx

        elif stype == "update_card":
            if callable(card_callback):
                tpl = str(step.get("value_template") or "{ocr_text}")
                val = (
                    tpl.replace("{ocr_text}", ctx["ocr_text"] or "--")
                    .replace("{count}", str(ctx["count"]))
                    .replace("{ref_name}", ctx["ref_name"] or "--")
                    .replace("{vlm_reason}", ctx["vlm_reason"] or "Verified")
                )
                card = {
                    "id": str(step.get("id") or f"pipe_{idx}"),
                    "title": str(step.get("title") or ctx["rule_label"]),
                    "value": val,
                    "status": str(step.get("status") or "Triggered"),
                    "subtitle": str(step.get("subtitle") or ctx["vlm_reason"] or ""),
                }
                try:
                    card_callback(card)
                except Exception:
                    pass
                ctx["trace"].append({"step": idx, "type": stype, "passed": True, "card": card})

    return True, ctx
