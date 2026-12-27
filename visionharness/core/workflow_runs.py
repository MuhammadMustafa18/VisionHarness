"""Persistent event traces and structured workflow logs."""

import csv
import json
import os
import re
import sqlite3
import time
import uuid
from contextlib import closing

from visionharness.core.alert_store import ALERTS_DIR, DATA_DIR


def _connect():
    os.makedirs(DATA_DIR, exist_ok=True)
    db = sqlite3.connect(os.path.join(DATA_DIR, "workflow_runs.sqlite3"), timeout=10)
    db.execute("""CREATE TABLE IF NOT EXISTS runs (
        id INTEGER PRIMARY KEY, session_id TEXT NOT NULL, rule_id TEXT NOT NULL,
        timestamp REAL NOT NULL, status TEXT NOT NULL, payload TEXT NOT NULL
    )""")
    db.execute("CREATE INDEX IF NOT EXISTS runs_by_rule ON runs(session_id, rule_id, id)")
    db.execute("""CREATE TABLE IF NOT EXISTS drafts (
        id TEXT PRIMARY KEY, session_id TEXT NOT NULL, created_at REAL NOT NULL, payload TEXT NOT NULL
    )""")
    return db


def save_draft(session_id, config):
    draft_id = f"draft_{uuid.uuid4().hex}"
    with closing(_connect()) as db, db:
        db.execute("INSERT INTO drafts VALUES (?, ?, ?, ?)", (draft_id, session_id, time.time(), json.dumps(config)))
    return draft_id


def get_draft(session_id, draft_id):
    with closing(_connect()) as db:
        row = db.execute("SELECT payload FROM drafts WHERE session_id = ? AND id = ?", (session_id, draft_id)).fetchone()
    return json.loads(row[0]) if row else None


def list_drafts(session_id, limit=20):
    with closing(_connect()) as db:
        rows = db.execute(
            "SELECT id, created_at, payload FROM drafts WHERE session_id = ? ORDER BY created_at DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
    return [
        {"draft_id": draft_id, "created_at": created_at, **json.loads(payload)}
        for draft_id, created_at, payload in rows
    ]


def delete_draft(session_id, draft_id):
    with closing(_connect()) as db, db:
        cursor = db.execute("DELETE FROM drafts WHERE session_id = ? AND id = ?", (session_id, draft_id))
        return cursor.rowcount > 0


def record_run(session_id, rule, event_time, track_ids, classes, count, status, result, alert_id=None):
    payload = {
        "label": rule.get("label"),
        "track_ids": list(track_ids or []),
        "classes": list(classes),
        "count": count,
        "zone": rule.get("zone_name"),
        "trigger": rule.get("line_trigger") or ("zone" if rule.get("zone_only") else "scene"),
        "logs": result.get("logs", []),
        "trace": result.get("trace", []),
        "alert_id": alert_id,
        "finished_at": time.time(),
    }
    with closing(_connect()) as db, db:
        cursor = db.execute(
            "INSERT INTO runs(session_id, rule_id, timestamp, status, payload) VALUES (?, ?, ?, ?, ?)",
            (session_id, rule["rule_id"], event_time, status, json.dumps(payload)),
        )
        return cursor.lastrowid


def finish_alert(run_id, *, alert_id=None, error=None):
    with closing(_connect()) as db, db:
        row = db.execute("SELECT payload FROM runs WHERE id = ?", (run_id,)).fetchone()
        payload = json.loads(row[0])
        payload["alert_id"] = alert_id
        payload["finished_at"] = time.time()
        if error:
            payload["trace"].append({"type": "emit_alert", "error": error})
        db.execute("UPDATE runs SET status = ?, payload = ? WHERE id = ?",
                   ("error" if error else "completed", json.dumps(payload), run_id))


def _query(session_id, rule_id):
    return (
        "SELECT id, rule_id, timestamp, status, payload FROM runs WHERE session_id = ?"
        + (" AND rule_id = ?" if rule_id else ""),
        (session_id, rule_id) if rule_id else (session_id,),
    )


def list_runs(session_id, rule_id=None, limit=20):
    with closing(_connect()) as db:
        sql, args = _query(session_id, rule_id)
        rows = db.execute(sql + " ORDER BY id DESC LIMIT ?", (*args, limit))
        return [
            {"id": run_id, "rule_id": rule, "timestamp": ts, "status": status, **json.loads(payload)}
            for run_id, rule, ts, status, payload in rows
        ]


def export_logs(session_id, rule_id, filename="workflow-logs.csv"):
    if not isinstance(filename, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}\.csv", filename, re.IGNORECASE):
        return {"error": "Use a simple CSV filename such as plates.csv."}
    export_dir = uuid.uuid4().hex
    folder = os.path.join(ALERTS_DIR, "workflow-exports", export_dir)
    path = os.path.join(folder, filename)
    count = 0
    os.makedirs(folder, exist_ok=True)
    with closing(_connect()) as db:
        sql, args = _query(session_id, rule_id)
        try:
            with open(path, "x", encoding="utf-8-sig", newline="") as output:
                writer = csv.writer(output)
                writer.writerow([
                    "run_id", "rule_id", "timestamp_utc", "track_ids", "classes", "label",
                    "ocr_text", "ocr_confidence", "crop_detected", "reference", "reference_score", "verification",
                ])
                for run_id, rule, timestamp, _, raw in db.execute(sql + " ORDER BY id", args):
                    event = json.loads(raw)
                    for log in event["logs"]:
                        values = [
                            run_id, rule, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(timestamp)),
                            ",".join(map(str, event["track_ids"])), ",".join(event["classes"]),
                            log["label"], log["ocr_text"], log.get("ocr_confidence"), log.get("crop_detected"),
                            log["ref_name"], log["ref_score"], log["vlm_reason"],
                        ]
                        writer.writerow([
                            "'" + value if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@"))
                            else value for value in values
                        ])
                        count += 1
        except Exception:
            if os.path.isfile(path):
                os.unlink(path)
            raise
    return {"path": os.path.abspath(path), "url": f"/output/alerts/workflow-exports/{export_dir}/{filename}", "rows": count}
