"""Zero-setup multi-channel alert & camera-health notification dispatcher.

Dispatches real-time CCTV alerts and camera-offline health events asynchronously
to any configured channels in `.env`:
  - Telegram Bot (`TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID`)
  - Discord Webhook (`DISCORD_WEBHOOK_URL`)
  - Generic JSON Webhook (`VISIONHARNESS_WEBHOOK_URL` — Slack, n8n, Home Assistant, etc.)
  - Local WhatsApp Baileys Bridge (`WHATSAPP_BRIDGE_URL`, when connected)
"""

import json
import os
import threading
import urllib.request
from typing import Any, Dict, Optional


def get_notification_config() -> Dict[str, Any]:
    """Return masked notification channel status for UI Settings."""
    return {
        "telegram": {
            "configured": bool(os.getenv("TELEGRAM_BOT_TOKEN") and os.getenv("TELEGRAM_CHAT_ID")),
            "chat_id": os.getenv("TELEGRAM_CHAT_ID", ""),
        },
        "discord": {
            "configured": bool(os.getenv("DISCORD_WEBHOOK_URL")),
        },
        "webhook": {
            "configured": bool(os.getenv("VISIONHARNESS_WEBHOOK_URL")),
            "url": os.getenv("VISIONHARNESS_WEBHOOK_URL", ""),
        },
    }


def _post_json(url: str, payload: Dict[str, Any], timeout: float = 8.0) -> None:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "VisionHarness/0.1"},
        method="POST",
    )
    urllib.request.urlopen(req, timeout=timeout).read()


def _send_telegram(text: str, image_path: Optional[str] = None) -> None:
    token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()
    if not token or not chat_id:
        return
    try:
        if image_path and os.path.exists(image_path):
            import requests

            with open(image_path, "rb") as f:
                requests.post(
                    f"https://api.telegram.org/bot{token}/sendPhoto",
                    data={"chat_id": chat_id, "caption": text[:1024]},
                    files={"photo": f},
                    timeout=10,
                )
        else:
            _post_json(
                f"https://api.telegram.org/bot{token}/sendMessage",
                {"chat_id": chat_id, "text": text[:4000]},
            )
    except Exception as exc:
        print(f"[Notifier] Telegram dispatch error: {exc}")


def _send_discord(text: str, image_path: Optional[str] = None) -> None:
    url = (os.getenv("DISCORD_WEBHOOK_URL") or "").strip()
    if not url:
        return
    try:
        if image_path and os.path.exists(image_path):
            import requests

            with open(image_path, "rb") as f:
                requests.post(
                    url,
                    data={"payload_json": json.dumps({"content": text[:1900]})},
                    files={"file": (os.path.basename(image_path), f, "image/jpeg")},
                    timeout=10,
                )
        else:
            _post_json(url, {"content": text[:1900]})
    except Exception as exc:
        print(f"[Notifier] Discord dispatch error: {exc}")


def _send_webhook(payload: Dict[str, Any]) -> None:
    url = (os.getenv("VISIONHARNESS_WEBHOOK_URL") or "").strip()
    if not url:
        return
    try:
        _post_json(url, payload)
    except Exception as exc:
        print(f"[Notifier] Webhook dispatch error: {exc}")


def _send_whatsapp(text: str, image_path: Optional[str] = None) -> None:
    wa_url = (os.getenv("WHATSAPP_BRIDGE_URL") or "http://127.0.0.1:3001").rstrip("/")
    auto_wa = os.getenv("VISIONHARNESS_AUTO_WHATSAPP", "1").lower() not in ("0", "false", "no")
    if not auto_wa:
        return
    try:
        payload: Dict[str, Any] = {"message": text}
        if image_path and os.path.exists(image_path):
            payload["image_path"] = os.path.abspath(image_path)
        _post_json(f"{wa_url}/api/whatsapp/send", payload, timeout=4.0)
    except Exception:
        # Silently skip when WhatsApp bridge isn't running/paired
        pass


def dispatch_alert_notifications(alert: Dict[str, Any]) -> None:
    """Fire-and-forget dispatch of an alert record to all configured notification channels."""
    def _worker() -> None:
        cam = alert.get("camera_label") or alert.get("session_id") or "Camera"
        label = alert.get("rule_label") or ", ".join(alert.get("detected_classes") or []) or "Detection"
        count = alert.get("count", 0)
        zone = alert.get("zone_name")
        vlm_reason = alert.get("vlm_reason")

        parts = [f"VisionHarness Alert · {cam}", f"Rule: {label} (count: {count})"]
        if zone:
            parts.append(f"Zone: {zone}")
        if vlm_reason:
            parts.append(f"VLM: {vlm_reason}")
        text = "\n".join(parts)
        img_path = alert.get("screenshot_path")

        _send_telegram(text, img_path)
        _send_discord(text, img_path)
        _send_webhook({"event": "vision_alert", "alert": alert})
        _send_whatsapp(text, img_path)

    threading.Thread(target=_worker, daemon=True).start()


def dispatch_health_notification(session_id: str, camera_label: str, status: str, detail: str = "") -> None:
    """Fire-and-forget dispatch when a live camera goes offline or recovers."""
    def _worker() -> None:
        text = f"VisionHarness Camera Health · {camera_label}\nStatus: {status.upper()}"
        if detail:
            text += f"\nDetail: {detail}"
        _send_telegram(text)
        _send_discord(text)
        _send_webhook(
            {
                "event": "camera_health",
                "session_id": session_id,
                "camera_label": camera_label,
                "status": status,
                "detail": detail,
            }
        )
        _send_whatsapp(text)

    threading.Thread(target=_worker, daemon=True).start()
