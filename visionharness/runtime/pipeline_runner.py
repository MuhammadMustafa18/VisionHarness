"""Evaluate a bounded workflow against a single frozen live event."""

from collections import deque
import math
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np


CONDITION_FIELDS = {
    "ocr_text": str, "ocr_confidence": float, "count": int, "ref_score": float,
    "vlm_reason": str, "crop_detected": bool,
}
ACTION_TYPES = {"log_event", "emit_alert", "save_snapshot"}
BRANCH_TYPES = {"if", "if_recent"}
TRACK_STATE_TYPES = {"remember", "if_recent"}
MAX_TRACK_MEMORY_SECONDS = 3600


def iter_pipeline_steps(steps):
    for step in steps:
        yield step
        if step["type"] in BRANCH_TYPES:
            yield from iter_pipeline_steps(step["then"])
            yield from iter_pipeline_steps(step.get("else", []))


def validate_event_pipeline(steps: Any, depth: int = 0) -> Optional[str]:
    required_fields = {"vlm_verify": "prompt", "crop_detect": "model", "reference_match": "reference_id"}
    fields = {
        "vlm_verify": {"prompt", "use_crop"},
        "crop_detect": {"model", "target_class", "conf", "require_match"},
        "ocr_read": {"min_conf", "include", "exclude"},
        "reference_match": {"reference_id", "threshold"},
        "update_card": {"id", "title", "value_template", "status", "subtitle"},
        "if": {"field", "op", "value", "then", "else"},
        "log_event": {"label"},
        "save_snapshot": {"source"},
        "emit_alert": set(),
        "remember": {"key"},
        "if_recent": {"key", "seconds", "then", "else"},
    }
    if not isinstance(steps, list) or len(steps) > 32 or depth > 4:
        return "Pipeline blocks must be lists of at most 32 steps, with at most four nested branches."
    for index, step in enumerate(steps, start=1):
        kind = step.get("type") if isinstance(step, dict) else None
        if not isinstance(kind, str) or kind not in fields:
            return f"Pipeline step {index} has an unsupported type: {kind!r}. Supported types: {', '.join(fields)}."
        unknown = step.keys() - fields[kind] - {"type"}
        if unknown:
            return f"Pipeline step {index} ({kind}) has unsupported options: {', '.join(sorted(unknown))}."
        field = required_fields.get(kind)
        if field and (not isinstance(step.get(field), str) or not step[field].strip()):
            return f"Pipeline step {index} ({kind}) requires {field}."
        for key in ("conf", "min_conf", "threshold"):
            if key in step and (type(step[key]) not in (int, float) or not 0 <= step[key] <= 1):
                return f"Pipeline step {index} requires a number between 0 and 1 for {key}."
        for key in ("exclude", "include"):
            if key in step and (
                not isinstance(step[key], list) or any(not isinstance(value, str) for value in step[key])
            ):
                return f"Pipeline step {index} requires a list of strings for {key}."
        for key in ("use_crop", "require_match"):
            if key in step and type(step[key]) is not bool:
                return f"Pipeline step {index} requires a boolean for {key}."
        if kind == "log_event" and "label" in step and not isinstance(step["label"], str):
            return f"Pipeline step {index} requires a string label."
        if kind == "save_snapshot" and step.get("source", "frame") not in ("frame", "crop"):
            return f"Pipeline step {index} requires source 'frame' or 'crop'."
        if kind in TRACK_STATE_TYPES:
            key = step.get("key")
            if not isinstance(key, str) or not key.strip() or len(key) > 64:
                return f"Pipeline step {index} requires a memory key of 1 to 64 characters."
        if kind == "if_recent":
            seconds = step.get("seconds")
            if type(seconds) not in (int, float) or not 0 < seconds <= MAX_TRACK_MEMORY_SECONDS:
                return f"Pipeline step {index} requires a lookback of up to {MAX_TRACK_MEMORY_SECONDS} seconds."
        if kind == "if":
            field, op, value = step.get("field"), step.get("op"), step.get("value")
            field_type = CONDITION_FIELDS.get(field) if isinstance(field, str) else None
            if field_type is str:
                operators, valid_value = ("eq", "contains"), isinstance(value, str)
                if field == "ocr_text":
                    operators += ("alnum_eq",)
                    if op == "alnum_eq":
                        valid_value = valid_value and any(char.isalnum() for char in value)
            elif field_type is bool:
                operators, valid_value = ("eq",), type(value) is bool
            else:
                operators = ("eq", "gte", "lte")
                valid_value = type(value) is int or (type(value) is float and math.isfinite(value))
            if field_type is None or op not in operators or not valid_value:
                return f"Pipeline step {index} has an invalid condition field, operator, or value."
        if kind in BRANCH_TYPES:
            for branch in ("then", "else"):
                error = validate_event_pipeline(step.get(branch, [] if branch == "else" else None), depth + 1)
                if error:
                    return f"Step {index} {branch}: {error}"
    if depth == 0 and sum(1 for _ in iter_pipeline_steps(steps)) > 64:
        return "Pipeline must contain at most 64 steps across all branches."
    return None


def _matches_condition(actual, expected, operator):
    if isinstance(actual, str):
        actual, expected = actual.strip().casefold(), expected.strip().casefold()
    if operator == "alnum_eq":
        actual = "".join(char for char in actual if char.isalnum())
        expected = "".join(char for char in expected if char.isalnum())
        return bool(actual) and actual == expected
    if operator == "contains":
        return bool(expected) and expected in actual
    if operator == "gte":
        return actual >= expected
    if operator == "lte":
        return actual <= expected
    return actual == expected


def _safe_crop(frame: np.ndarray, xyxy: Optional[List[float]]) -> Optional[np.ndarray]:
    if xyxy is None:
        return frame
    if frame is None or len(xyxy) < 4:
        return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(max(0, float(v))) for v in xyxy[:4]]
    x2 = min(w, x2)
    y2 = min(h, y2)
    if x2 <= x1 + 6 or y2 <= y1 + 6:
        return None
    return frame[y1:y2, x1:x2]


def run_event_pipeline(
    steps: List[Dict[str, Any]],
    frame: np.ndarray,
    box_xyxy: Optional[List[float]] = None,
    rule_label: str = "Alert",
    detected_classes: Optional[List[str]] = None,
    count: int = 1,
    card_callback=None,
    event_timestamp: Optional[float] = None,
    track_memory: Optional[Dict[str, float]] = None,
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
        "ocr_confidence": 0.0,
        "crop_detected": False,
        "vlm_reason": "",
        "ref_name": "",
        "ref_score": 0.0,
        "trace": [],
        "logs": [],
        "snapshots": [],
        "emit_alert": False,
        "track_memory": dict(track_memory or {}),
    }

    error = validate_event_pipeline(steps)
    if error:
        ctx["trace"].append({"passed": False, "error": error})
        return False, ctx
    if box_xyxy is not None and ctx["crop"] is None:
        ctx["trace"].append({"passed": False, "error": "The event crop is outside the image or too small."})
        return False, ctx

    ctx["legacy_alert"] = not any(step["type"] in ACTION_TYPES for step in iter_pipeline_steps(steps))
    remaining = deque(steps)
    idx = -1
    while remaining:
        idx += 1
        step = remaining.popleft()
        stype = str(step.get("type") or "").strip().lower()

        if stype in BRANCH_TYPES:
            if stype == "if":
                matched = _matches_condition(ctx[step["field"]], step["value"], step["op"])
            else:
                remembered = (track_memory or {}).get(step["key"])
                matched = (
                    remembered is not None and event_timestamp is not None
                    and 0 <= event_timestamp - remembered <= step["seconds"]
                )
            branch = "then" if matched else "else"
            ctx["trace"].append({"step": idx, "type": stype, "branch": branch})
            remaining.extendleft(reversed(step.get(branch, [])))

        elif stype == "remember":
            if event_timestamp is None:
                ctx["trace"].append({"step": idx, "type": stype, "error": "Track timestamp unavailable."})
                return False, ctx
            ctx["track_memory"][step["key"]] = event_timestamp
            ctx["trace"].append({"step": idx, "type": stype, "key": step["key"]})

        elif stype == "log_event":
            ctx["logs"].append({
                "label": step.get("label") or ctx["rule_label"],
                "ocr_text": ctx["ocr_text"],
                "ocr_confidence": ctx["ocr_confidence"],
                "crop_detected": ctx["crop_detected"],
                "ref_name": ctx["ref_name"],
                "ref_score": ctx["ref_score"],
                "vlm_reason": ctx["vlm_reason"],
            })
            ctx["trace"].append({"step": idx, "type": stype, "passed": True})

        elif stype == "save_snapshot":
            source = step.get("source", "frame")
            if source == "crop" and ctx["crop"] is ctx["frame"]:
                ctx["trace"].append({"step": idx, "type": stype, "error": "No object crop is available."})
                return False, ctx
            trace = {"step": idx, "type": stype, "source": source, "planned": True}
            ctx["trace"].append(trace)
            ctx["snapshots"].append((trace, ctx[source]))

        elif stype == "emit_alert":
            ctx["emit_alert"] = True
            ctx["trace"].append({"step": idx, "type": stype, "passed": True})

        elif stype == "vlm_verify":
            from visionharness.runtime.vlm_verifier import verify_alert_frame

            prompt = str(step.get("prompt") or "").strip()
            target_img = ctx["crop"] if step.get("use_crop") else ctx["frame"]
            encoded, jpg = cv2.imencode(".jpg", target_img, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if not encoded:
                ctx["trace"].append({"step": idx, "type": stype, "passed": False, "error": "Could not encode the event image."})
                return False, ctx
            verdict = verify_alert_frame(jpg.tobytes(), prompt)
            ok = verdict.get("confirmed") is True and verdict.get("provider") not in ("none", "fallback")
            ctx["vlm_reason"] = str(verdict.get("reason") or "")
            ctx["trace"].append({"step": idx, "type": stype, "passed": ok, "reason": ctx["vlm_reason"]})
            if not ok:
                return False, ctx

        elif stype == "crop_detect":
            from visionharness.runtime.model_pool import ModelPool

            model_name = str(step["model"]).strip()
            target_cls = str(step.get("target_class") or "").strip().lower()
            conf = float(step.get("conf", 0.25))
            require_match = bool(step.get("require_match", True))
            ctx["crop_detected"] = False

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
                    names = handle.model.names
                    for b in boxes:
                        cid = int(b.cls[0])
                        bconf = float(b.conf[0])
                        cname = str(names.get(cid, "") if isinstance(names, dict) else names[cid]).lower()
                        if target_cls and cname != target_cls:
                            continue
                        if bconf > best_conf:
                            best_conf = bconf
                            best_xyxy = [float(v) for v in b.xyxy[0].tolist()]
                if best_xyxy is not None:
                    crop = _safe_crop(ctx["crop"], best_xyxy)
                    if crop is None:
                        ctx["trace"].append({"step": idx, "type": stype, "passed": False, "reason": "invalid_crop"})
                        return False, ctx
                    ctx["crop"] = crop
                    ctx["crop_detected"] = True
                    ctx["trace"].append({"step": idx, "type": stype, "passed": True, "conf": round(best_conf, 3)})
                else:
                    ctx["trace"].append({"step": idx, "type": stype, "passed": not require_match, "reason": "no_match"})
                    if require_match:
                        return False, ctx
            except Exception as exc:
                ctx["trace"].append({"step": idx, "type": stype, "passed": False, "error": str(exc)})
                return False, ctx

        elif stype == "ocr_read":
            from visionharness.runtime.ocr_reader import is_ocr_available, read_text

            if not is_ocr_available():
                ctx["trace"].append({"step": idx, "type": stype, "passed": False, "error": "ocr_unavailable"})
                return False, ctx
            min_conf = float(step.get("min_conf", 0.45))
            res = read_text(ctx["crop"], min_conf=min_conf)
            txt = str(res.get("text") or "").strip()
            norm = txt.upper()
            ctx["ocr_text"] = txt
            ctx["ocr_confidence"] = float(res.get("confidence") or 0.0)

            excl = [str(x).strip().upper() for x in (step.get("exclude") or []) if str(x).strip()]
            incl = [str(x).strip().upper() for x in (step.get("include") or []) if str(x).strip()]
            passed = bool(norm)
            if excl and norm and any(ex in norm for ex in excl):
                passed = False
            elif incl and (not norm or not any(inc in norm for inc in incl)):
                passed = False
            ctx["trace"].append({
                "step": idx, "type": stype, "passed": passed, "text": txt, "confidence": ctx["ocr_confidence"],
            })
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
                except Exception as exc:
                    ctx["trace"].append({"step": idx, "type": stype, "passed": False, "error": str(exc)})
                    return False, ctx
                ctx["trace"].append({"step": idx, "type": stype, "passed": True, "card": card})
            else:
                ctx["trace"].append({"step": idx, "type": stype, "passed": False, "error": "Dashboard is unavailable."})
                return False, ctx

    return True, ctx
