"""Timestamped JSONL event log for time-windowed CCTV queries (e.g. 'before 4:55 PM')."""

import datetime
import json
import os
import threading
import time
from typing import Any, Dict, List, Optional

DATA_DIR = os.getenv("VISIONHARNESS_DATA_DIR", ".")
OUTPUTS_DIR = os.getenv("VISIONHARNESS_OUTPUTS_DIR", os.path.join(DATA_DIR, "output"))
EVENTS_FILE = os.path.join(OUTPUTS_DIR, "events.jsonl")

_lock = threading.Lock()


def log_event(
    session_id: str,
    event_type: str,
    object_class: str = "object",
    count: int = 1,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Append a timestamped detection/crossing event to events.jsonl."""
    now = time.time()
    record = {
        "epoch": now,
        "timestamp": datetime.datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M:%S"),
        "session_id": session_id,
        "event_type": event_type,
        "object_class": (object_class or "object").lower(),
        "count": int(count),
    }
    if meta:
        record["meta"] = meta

    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    line = json.dumps(record) + "\n"
    with _lock:
        with open(EVENTS_FILE, "a", encoding="utf-8") as f:
            f.write(line)
    return record


def _parse_time_to_epoch(val: Optional[str]) -> Optional[float]:
    """Parse ISO datetime, 'HH:MM', 'HH:MM:SS', or '4:55 PM' (today) into epoch seconds."""
    if not val:
        return None
    s = str(val).strip()
    if not s:
        return None

    # Try full ISO / YYYY-MM-DD HH:MM:SS
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M"):
        try:
            return datetime.datetime.strptime(s, fmt).timestamp()
        except ValueError:
            pass

    # Try time-of-day formats anchored to today's local date
    today = datetime.date.today()
    for fmt in ("%I:%M %p", "%I:%M:%S %p", "%I:%M%p", "%H:%M:%S", "%H:%M"):
        try:
            t = datetime.datetime.strptime(s.upper(), fmt).time()
            return datetime.datetime.combine(today, t).timestamp()
        except ValueError:
            pass

    return None


def query_events(
    session_id: Optional[str] = None,
    event_type: Optional[str] = None,
    object_class: Optional[str] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
) -> Dict[str, Any]:
    """Aggregate timestamped events within an optional time window."""
    start_ep = _parse_time_to_epoch(start_time)
    end_ep = _parse_time_to_epoch(end_time)

    if not os.path.exists(EVENTS_FILE):
        return {
            "status": "success",
            "total_count": 0,
            "by_event_type": {},
            "by_class": {},
            "recent_events": [],
        }

    total = 0
    by_type: Dict[str, int] = {}
    by_class: Dict[str, int] = {}
    by_hour: Dict[str, int] = {}
    matched: List[Dict[str, Any]] = []

    with _lock:
        with open(EVENTS_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                if session_id and ev.get("session_id") != session_id:
                    continue
                if event_type and ev.get("event_type") != event_type:
                    continue
                if object_class and ev.get("object_class", "").lower() != object_class.lower():
                    continue
                ep = float(ev.get("epoch", 0))
                if start_ep is not None and ep < start_ep:
                    continue
                if end_ep is not None and ep > end_ep:
                    continue

                c = int(ev.get("count", 1))
                total += c
                et = ev.get("event_type", "unknown")
                oc = ev.get("object_class", "object")
                by_type[et] = by_type.get(et, 0) + c
                by_class[oc] = by_class.get(oc, 0) + c
                ts_str = str(ev.get("timestamp") or "")
                if len(ts_str) >= 13:
                    hr_key = ts_str[:13] + ":00"
                    by_hour[hr_key] = by_hour.get(hr_key, 0) + c
                matched.append(ev)

    return {
        "status": "success",
        "total_count": total,
        "by_event_type": by_type,
        "by_class": by_class,
        "by_hour": dict(sorted(by_hour.items())),
        "window": {"start_time": start_time, "end_time": end_time},
        "recent_events": matched[-15:],
    }
