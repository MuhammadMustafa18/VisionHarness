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


def _parse_verdict(raw_text: str) -> Dict[str, Any]:
    text = (raw_text or "").strip()
    # Try JSON extraction first
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict) and "confirmed" in obj:
                return {
                    "confirmed": bool(obj["confirmed"]),
                    "reason": str(obj.get("reason") or text[:180]),
                }
        except Exception:
            pass

    lower = text.lower()
    if lower.startswith("no") or '"confirmed": false' in lower or "false alarm" in lower:
        return {"confirmed": False, "reason": text[:180] or "Rejected by VLM verifier."}
    return {"confirmed": True, "reason": text[:180] or "Confirmed by VLM verifier."}


def _verify_anthropic(jpeg_bytes: bytes, question: str, timeout_sec: float) -> Dict[str, Any]:
    base_url = (os.getenv("ANTHROPIC_BASE_URL") or "https://api.anthropic.com").rstrip("/")
    api_key = os.getenv("ANTHROPIC_AUTH_TOKEN") or os.getenv("ANTHROPIC_API_KEY")
    model = os.getenv("ANTHROPIC_MODEL") or "claude-sonnet-4-5"
    if not api_key:
        raise RuntimeError("No Anthropic key configured")

    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    body = {
        "model": model,
        "max_tokens": 180,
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
                    {
                        "type": "text",
                        "text": (
                            "You are a CCTV alert verifier. Inspect this camera frame and answer the check.\n"
                            f"Check: {question}\n"
                            'Respond ONLY with compact JSON: {"confirmed": true|false, "reason": "short 1-sentence reason"}'
                        ),
                    },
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
    txt = " ".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
    verdict = _parse_verdict(txt)
    verdict["provider"] = "anthropic"
    return verdict


def _verify_gemini(jpeg_bytes: bytes, question: str, timeout_sec: float) -> Dict[str, Any]:
    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("GEMINI_MODEL") or "gemini-2.5-flash"
    if not api_key:
        raise RuntimeError("No Gemini key configured")

    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    body = {
        "contents": [
            {
                "parts": [
                    {
                        "text": (
                            "You are a CCTV alert verifier. Inspect this camera frame and answer the check.\n"
                            f"Check: {question}\n"
                            'Respond ONLY with compact JSON: {"confirmed": true|false, "reason": "short 1-sentence reason"}'
                        )
                    },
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
    txt = " ".join(p.get("text", "") for p in parts if isinstance(p, dict))
    verdict = _parse_verdict(txt)
    verdict["provider"] = "gemini"
    return verdict


def verify_alert_frame(
    jpeg_bytes: bytes,
    verify_prompt: str,
    timeout_sec: float = 12.0,
) -> Dict[str, Any]:
    """Verify an alert snapshot against `verify_prompt`. Fails open if unconfigured."""
    if not verify_prompt or not verify_prompt.strip():
        return {"confirmed": True, "reason": "No VLM verification prompt set.", "provider": "none"}

    # Prefer Gemini for fast multimodal vision if configured, otherwise Anthropic
    errors = []
    if os.getenv("GEMINI_API_KEY"):
        try:
            return _verify_gemini(jpeg_bytes, verify_prompt, timeout_sec)
        except Exception as exc:
            errors.append(f"gemini: {exc}")

    if os.getenv("ANTHROPIC_AUTH_TOKEN") or os.getenv("ANTHROPIC_API_KEY"):
        try:
            return _verify_anthropic(jpeg_bytes, verify_prompt, timeout_sec)
        except Exception as exc:
            errors.append(f"anthropic: {exc}")

    reason = (
        f"VLM verification unavailable ({'; '.join(errors)}); failing open."
        if errors
        else "No VLM API key configured; failing open."
    )
    return {"confirmed": True, "reason": reason, "provider": "fallback"}
