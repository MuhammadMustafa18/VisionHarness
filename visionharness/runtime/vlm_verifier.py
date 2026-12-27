"""Two-stage VLM alert verifier for false-positive suppression.

When a fast YOLO rule triggers on a live CCTV frame, an optional `verify_prompt`
on the rule sends the JPEG snapshot to a Vision-Language Model (Anthropic Messages
API or Google Gemini API) for semantic confirmation before logging/notifying.
Fails open if no VLM credentials are configured so critical alerts are never silently lost.
"""

import base64
import json
import os
import urllib.request
from typing import Any, Dict


def is_verifier_configured() -> bool:
    return any(os.getenv(key) for key in ("GEMINI_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY"))


def _parse_verdict(raw_text: str) -> Dict[str, Any]:
    text = (raw_text or "").strip()
    # Try JSON extraction first
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict) and isinstance(obj.get("confirmed"), bool):
                return {
                    "confirmed": obj["confirmed"],
                    "reason": str(obj.get("reason") or text[:180]),
                }
        except Exception:
            pass

    lower = text.lower()
    if lower.startswith("no") or '"confirmed": false' in lower or "false alarm" in lower:
        return {"confirmed": False, "reason": text[:180] or "Rejected by VLM verifier."}
    return {"confirmed": False, "reason": "Verifier did not return a valid confirmation."}


def _call_anthropic_vision(
    jpeg_bytes: bytes,
    prompt_text: str,
    max_tokens: int,
    timeout_sec: float,
) -> str:
    base_url = (os.getenv("ANTHROPIC_BASE_URL") or "https://api.anthropic.com").rstrip("/")
    api_key = os.getenv("ANTHROPIC_AUTH_TOKEN") or os.getenv("ANTHROPIC_API_KEY")
    model = os.getenv("ANTHROPIC_MODEL") or "claude-sonnet-4-5"
    if not api_key:
        raise RuntimeError("No Anthropic key configured")

    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    body = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": b64,
                        },
                    },
                    {"type": "text", "text": prompt_text},
                ],
            }
        ],
    }
    req = urllib.request.Request(
        f"{base_url}/v1/messages",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    blocks = data.get("content") or []
    return " ".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")


def _call_gemini_vision(jpeg_bytes: bytes, prompt_text: str, timeout_sec: float) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite"
    if not api_key:
        raise RuntimeError("No Gemini key configured")

    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    body = {
        "contents": [
            {
                "parts": [
                    {"text": prompt_text},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                ]
            }
        ]
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    parts = (((data.get("candidates") or [{}])[0]).get("content") or {}).get("parts") or []
    return " ".join(p.get("text", "") for p in parts if isinstance(p, dict))


def call_vlm_on_frame(
    jpeg_bytes: bytes,
    prompt_text: str,
    max_tokens: int = 350,
    timeout_sec: float = 15.0,
) -> Dict[str, Any]:
    """Run multimodal VLM prompt on a JPEG frame, preferring Gemini then Anthropic."""
    errors = []
    if os.getenv("GEMINI_API_KEY"):
        try:
            txt = _call_gemini_vision(jpeg_bytes, prompt_text, timeout_sec)
            return {"ok": True, "text": txt, "provider": "gemini"}
        except Exception as exc:
            errors.append(f"gemini: {exc}")

    if os.getenv("ANTHROPIC_AUTH_TOKEN") or os.getenv("ANTHROPIC_API_KEY"):
        try:
            txt = _call_anthropic_vision(jpeg_bytes, prompt_text, max_tokens, timeout_sec)
            return {"ok": True, "text": txt, "provider": "anthropic"}
        except Exception as exc:
            errors.append(f"anthropic: {exc}")

    return {
        "ok": False,
        "text": "",
        "provider": "fallback",
        "error": "; ".join(errors) if errors else "No VLM API key configured.",
    }


def analyze_live_scene(jpeg_bytes: bytes, goal: str = "") -> Dict[str, Any]:
    """Inspect a live stream frame with VLM to determine scene type, objects, and strategy."""
    prompt = (
        "You are a Computer Vision Architect inspecting a live camera or screen-share frame.\n"
        f"User goal: {goal or 'Understand the scene and recommend a detection/counting setup.'}\n"
        "Respond ONLY with valid JSON (no markdown fences) matching:\n"
        "{\n"
        '  "scene_type": "dynamic_flow" | "static_scene",\n'
        '  "summary": "1-2 sentence description of what is visible and whether objects are moving (e.g. conveyor belt, doorway, traffic) or static (e.g. still image, parked scene)",\n'
        '  "observed_objects": ["class1", "class2"],\n'
        '  "recommended_strategy": "line_crossing" | "polygon_zone" | "direct_detection",\n'
        '  "recommended_classes": ["bottle"],\n'
        '  "recommended_model": "yolo11n.pt" | "yolo11s.pt" | "yolov8s-worldv2.pt",\n'
        '  "suggested_line": {"name": "counting_line", "start": {"x": 0.5, "y": 0.15}, "end": {"x": 0.5, "y": 0.85}} | null,\n'
        '  "reason": "short explanation of why this strategy and model fit"\n'
        "}\n"
        "Use yolo11s.pt when target objects appear small/distant; use yolov8s-worldv2.pt for non-COCO custom objects."
    )
    res = call_vlm_on_frame(jpeg_bytes, prompt, max_tokens=450, timeout_sec=18.0)
    if not res["ok"]:
        return {
            "status": "unavailable",
            "provider": res["provider"],
            "error": res.get("error"),
            "scene_type": "unknown",
            "recommended_strategy": "direct_detection",
        }
    raw = (res["text"] or "").strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(raw[start : end + 1])
            if isinstance(parsed, dict):
                parsed["status"] = "success"
                parsed["provider"] = res["provider"]
                return parsed
        except Exception:
            pass
    return {
        "status": "success",
        "provider": res["provider"],
        "scene_type": "unknown",
        "summary": raw[:400],
        "recommended_strategy": "direct_detection",
    }


def verify_alert_frame(
    jpeg_bytes: bytes,
    verify_prompt: str,
    timeout_sec: float = 12.0,
) -> Dict[str, Any]:
    """Verify an alert snapshot against an explicit visual check."""
    if not verify_prompt or not verify_prompt.strip():
        return {"confirmed": True, "reason": "No VLM verification prompt set.", "provider": "none"}

    prompt = (
        "You are a CCTV alert verifier. Inspect this camera frame and answer the check.\n"
        f"Check: {verify_prompt}\n"
        'Respond ONLY with compact JSON: {"confirmed": true|false, "reason": "short 1-sentence reason"}'
    )
    res = call_vlm_on_frame(jpeg_bytes, prompt, max_tokens=180, timeout_sec=timeout_sec)
    if res["ok"]:
        verdict = _parse_verdict(res["text"])
        verdict["provider"] = res["provider"]
        return verdict

    reason = (
        f"VLM verification unavailable ({res.get('error')})."
        if res.get("error")
        else "No VLM API key configured."
    )
    return {"confirmed": False, "reason": reason, "provider": "fallback"}
