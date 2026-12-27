"""Unified VisionOps Tool Executor for the Native Python Agent Harness.

Wraps the existing core CV tools from `react_agent.execute_tool` and adds
domain tools for video inspection, frame extraction, live CCTV management,
camera discovery, dwell/count alert rules, time-windowed event queries,
WhatsApp alert dispatch, and reusable workflow management.
"""

import os
import json
import time
import urllib.request
from typing import Any, Dict

from visionharness.agent.react_agent import execute_tool as execute_legacy_tool
from visionharness.core.spec import WorkflowSpec
from visionharness.core.alert_store import list_alerts as store_list_alerts
from visionharness.core.event_log import query_events as store_query_events
from visionharness.core.live_state import remove_live_stream_state
from visionharness.runtime.live_stream import LiveStreamRegistry, _parse_hhmm
from visionharness.runtime.camera_discovery import (
    discover_lan_cameras,
    build_candidate_urls,
    probe_camera_url,
)
from visionharness.runtime.model_hub import (
    search_hf_yolo_models,
    download_hf_model,
    download_ultralytics_model,
    list_cached_models,
)
from visionharness.runtime.system_compat import (
    MODELS_CACHE_DIR,
    check_model_compatibility,
    get_system_profile,
)

DATA_DIR = os.getenv("VISIONHARNESS_DATA_DIR", ".")
WORKFLOWS_DIR = os.getenv("VISIONHARNESS_WORKFLOWS_DIR", os.path.join(DATA_DIR, "workflows"))
UPLOADS_DIR = os.getenv("VISIONHARNESS_UPLOADS_DIR", os.path.join(DATA_DIR, "uploads"))
WHATSAPP_BRIDGE_URL = os.getenv("WHATSAPP_BRIDGE_URL", "http://127.0.0.1:3001")

LEGACY_TOOLS = {
    "vlm_ground_scene",
    "get_scene_grounding",
    "query_inference_results",
    "search_components",
    "open_geometry_editor",
    "get_geometry_history",
    "run_pipeline",
}


def _inspect_video_metadata(tool_input: Dict[str, Any], workspace: Dict[str, Any]) -> Dict[str, Any]:
    import cv2

    video_path = tool_input.get("video_path") or workspace.get("video_path")
    if not video_path or not os.path.exists(video_path):
        return {"error": f"Video path '{video_path}' not found on server."}

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"error": f"Unable to open video file '{video_path}'."}

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        codec = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)]).strip()
        duration_sec = round(frame_count / fps, 2) if fps > 0 and frame_count > 0 else 0.0
        size_mb = round(os.path.getsize(video_path) / (1024 * 1024), 2)
    finally:
        cap.release()

    return {
        "status": "success",
        "video_path": video_path,
        "video_name": os.path.basename(video_path),
        "width": width,
        "height": height,
        "fps": round(fps, 2),
        "frame_count": frame_count,
        "duration_sec": duration_sec,
        "codec": codec or "unknown",
        "file_size_mb": size_mb,
    }


def _extract_frame(tool_input: Dict[str, Any], workspace: Dict[str, Any]) -> Dict[str, Any]:
    import cv2

    video_path = tool_input.get("video_path") or workspace.get("video_path")
    if not video_path or not os.path.exists(video_path):
        return {"error": f"Video path '{video_path}' not found on server."}

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"error": f"Unable to open video file '{video_path}'."}

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_index = tool_input.get("frame_index")
        timestamp_sec = tool_input.get("timestamp_sec")

        if frame_index is not None:
            target_idx = max(0, min(int(frame_index), max(0, total_frames - 1)))
        elif timestamp_sec is not None:
            target_idx = max(0, min(int(float(timestamp_sec) * fps), max(0, total_frames - 1)))
        else:
            target_idx = total_frames // 2 if total_frames > 0 else 0

        cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            return {"error": f"Failed to read frame at index {target_idx}."}

        os.makedirs(UPLOADS_DIR, exist_ok=True)
        fname = f"frame_{int(time.time())}_{target_idx}.jpg"
        out_path = os.path.join(UPLOADS_DIR, fname)
        cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        h, w = frame.shape[:2]
    finally:
        cap.release()

    return {
        "status": "success",
        "frame_path": out_path,
        "frame_url": f"/uploads/{fname}",
        "frame_index": target_idx,
        "timestamp_sec": round(target_idx / fps, 2) if fps > 0 else 0.0,
        "width": w,
        "height": h,
    }


def _manage_live_stream(tool_input: Dict[str, Any], workspace: Dict[str, Any]) -> Dict[str, Any]:
    action = (tool_input.get("action") or "telemetry").lower()
    session_id = tool_input.get("session_id") or workspace.get("session_id") or "default_live"

    if action in ("telemetry", "status"):
        worker = LiveStreamRegistry.get(session_id)
        if not worker:
            return {"status": "offline", "session_id": session_id, "fps": 0, "active_tracks": 0}
        return {"status": "online", "session_id": session_id, "telemetry": worker.get_telemetry()}

    if action == "connect":
        stream_url = tool_input.get("stream_url") or workspace.get("stream_url")
        if not stream_url:
            return {"error": "stream_url is required to connect a live camera."}
        worker = LiveStreamRegistry.get_or_create(session_id, stream_url)
        snap = worker.connect_and_capture_snapshot()
        if snap is None:
            return {"error": f"Could not connect to camera stream at '{stream_url}'."}
        worker.start()
        return {
            "status": "connected",
            "session_id": session_id,
            "stream_url": stream_url,
            "telemetry": worker.get_telemetry(),
        }

    if action == "update_spec":
        worker = LiveStreamRegistry.get(session_id)
        if not worker:
            return {"error": f"No active live stream for session '{session_id}'."}
        spec_dict = tool_input.get("spec")
        class_keys = [key for key in ("classes", "detector_classes") if key in tool_input]
        if class_keys:
            classes = tool_input[class_keys[0]]
            if len(class_keys) != 1 or spec_dict is not None:
                return {"error": "Provide either spec or one detector class list, not both."}
            if not isinstance(classes, list) or not classes or any(not isinstance(name, str) or not name.strip() for name in classes):
                return {"error": "classes must be a nonempty list of detector class names."}
            spec_dict = {"detector": {"classes": classes}}
        if not isinstance(spec_dict, dict) or not spec_dict:
            return {"error": "Provide an explicit update, for example spec={\"detector\": {\"classes\": [\"car\"]}}."}
        base_spec = worker.spec.model_dump() if worker.spec else {"id": f"live_{session_id}"}
        if isinstance(spec_dict, dict):
            merged = dict(base_spec)
            for k, v in spec_dict.items():
                if k == "detector" and isinstance(v, dict) and isinstance(merged.get("detector"), dict):
                    merged["detector"] = {**merged["detector"], **v}
                elif k == "tracker" and isinstance(v, dict) and isinstance(merged.get("tracker"), dict):
                    merged["tracker"] = {**merged["tracker"], **v}
                else:
                    merged[k] = v
            spec_dict = merged
        spec = WorkflowSpec.model_validate(spec_dict)
        if spec.model_dump() == base_spec:
            return {"status": "unchanged", "session_id": session_id, "spec": base_spec}
        try:
            worker.update_spec(spec)
        except (ValueError, RuntimeError) as exc:
            return {"error": str(exc)}
        dumped = worker.spec.model_dump()
        workspace["spec"] = dumped
        return {"status": "updated", "session_id": session_id, "spec": dumped}

    if action == "stop":
        if not LiveStreamRegistry.get(session_id):
            return {"status": "offline", "session_id": session_id}
        LiveStreamRegistry.stop(session_id)
        remove_live_stream_state(session_id)
        return {"status": "stopped", "session_id": session_id}

    return {"error": f"Unsupported live stream action '{action}'. Use: telemetry, connect, update_spec, stop."}


def _send_whatsapp_alert(tool_input: Dict[str, Any], workspace: Dict[str, Any]) -> Dict[str, Any]:
    message = tool_input.get("message")
    if not message:
        return {"error": "message is required to send a WhatsApp alert."}

    payload: Dict[str, Any] = {"message": message}
    if tool_input.get("image_path"):
        payload["imagePath"] = tool_input["image_path"]
    if tool_input.get("to"):
        payload["to"] = tool_input["to"]

    url = f"{WHATSAPP_BRIDGE_URL.rstrip('/')}/api/send"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(body)
            except Exception:
                parsed = {"raw": body}
            if not isinstance(parsed, dict) or parsed.get("success") is not True or not parsed.get("messageId"):
                return {"status": "error", "error": "The WhatsApp bridge did not confirm a message ID."}
            return {"status": "sent", "bridge_response": parsed}
    except Exception as e:
        return {
            "status": "error",
            "error": f"WhatsApp bridge unreachable or failed at {url}: {str(e)}",
        }


def _manage_workflows(tool_input: Dict[str, Any], workspace: Dict[str, Any]) -> Dict[str, Any]:
    action = (tool_input.get("action") or "list").lower()
    os.makedirs(WORKFLOWS_DIR, exist_ok=True)

    if action == "list":
        items = []
        for fname in sorted(os.listdir(WORKFLOWS_DIR)):
            if fname.endswith(".json"):
                path = os.path.join(WORKFLOWS_DIR, fname)
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    items.append({
                        "id": data.get("id", fname[:-5]),
                        "name": data.get("name", fname[:-5]),
                        "description": data.get("description", ""),
                        "file": fname,
                    })
                except Exception:
                    pass
        return {"status": "success", "workflows": items}

    if action == "get":
        wf_id = tool_input.get("workflow_id")
        if not wf_id:
            return {"error": "workflow_id is required for action='get'."}
        path = os.path.join(WORKFLOWS_DIR, f"{wf_id}.json")
        if not os.path.exists(path):
            return {"error": f"Workflow '{wf_id}' not found."}
        with open(path, "r", encoding="utf-8") as f:
            return {"status": "success", "workflow": json.load(f)}

    if action == "save":
        spec_dict = tool_input.get("spec") or workspace.get("spec")
        if not spec_dict:
            return {"error": "spec is required for action='save'."}
        spec = WorkflowSpec.model_validate(spec_dict)
        path = os.path.join(WORKFLOWS_DIR, f"{spec.id}.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write(spec.model_dump_json(indent=2))
        return {"status": "saved", "id": spec.id, "path": path}

    return {"error": f"Unsupported workflow action '{action}'. Use: list, get, save."}


def _discover_cameras(tool_input: Dict[str, Any], workspace: Dict[str, Any]) -> Dict[str, Any]:
    timeout_sec = float(tool_input.get("timeout_sec") or 1.8)
    scan_subnet = tool_input.get("scan_subnet", True)
    return discover_lan_cameras(timeout_sec=timeout_sec, scan_subnet=bool(scan_subnet))


def _connect_camera_auto(tool_input: Dict[str, Any], workspace: Dict[str, Any]) -> Dict[str, Any]:
    ip = (tool_input.get("ip") or "").strip()
    if not ip:
        return {"error": "ip is required (or use '0' with manage_live_stream for local webcam)."}
    username = tool_input.get("username") or ""
    password = tool_input.get("password") or ""
    brand = tool_input.get("brand") or "auto"
    session_id = tool_input.get("session_id") or workspace.get("session_id") or "default_live"

    candidates = build_candidate_urls(ip, username=username, password=password, brand=brand)
    tried = []
    for url in candidates:
        tried.append(url)
        if probe_camera_url(url):
            worker = LiveStreamRegistry.get_or_create(session_id, url)
            snap = worker.connect_and_capture_snapshot()
            if snap is not None:
                worker.start()
                workspace["stream_url"] = url
                return {
                    "status": "connected",
                    "session_id": session_id,
                    "stream_url": url,
                    "brand": brand,
                    "telemetry": worker.get_telemetry(),
                }

    return {
        "status": "failed",
        "error": f"Could not connect to camera at {ip} after trying {len(tried)} common RTSP/HTTP paths. Verify credentials and ensure RTSP is enabled on the camera.",
        "tried_count": len(tried),
    }


def _set_alert_rule(tool_input: Dict[str, Any], workspace: Dict[str, Any]) -> Dict[str, Any]:
    session_id = tool_input.get("session_id") or workspace.get("session_id") or "default_live"
    action = (tool_input.get("action") or "set").lower()
    draft_id = tool_input.get("draft_id")
    if action == "save_draft":
        from visionharness.core.workflow_runs import save_draft
        from visionharness.runtime.pipeline_runner import validate_event_pipeline

        config = {key: value for key, value in tool_input.items() if key not in (
            "action", "draft_id", "session_id", "rule_id", "filename", "limit",
        )}
        if "pipeline" in config:
            error = validate_event_pipeline(config["pipeline"])
            if error:
                return {"error": error}
        return {"status": "draft_saved", "draft_id": save_draft(session_id, config), "session_id": session_id}
    if draft_id:
        from visionharness.core.workflow_runs import get_draft

        if action not in ("get_draft", "validate", "preview", "add"):
            return {"error": "A draft_id can be used with get_draft, validate, preview, or add."}
        config = get_draft(session_id, draft_id)
        if config is None:
            return {"error": "Workflow draft not found for this session."}
        if action == "get_draft":
            return {"status": "draft", "draft_id": draft_id, "config": config}
        tool_input = {**config, "rule_id": "rule_" + draft_id.removeprefix("draft_")}
    elif action == "get_draft":
        return {"error": "Provide a draft_id to retrieve the saved configuration."}

    if action == "export_report":
        from visionharness.core.workflow_reports import export_report

        return export_report(
            session_id, filename=tool_input.get("filename"), rule_id=tool_input.get("rule_id"),
            start_date=tool_input.get("start_date"), end_date=tool_input.get("end_date"),
            ocr_only=bool(tool_input.get("ocr_only")), alerts_only=bool(tool_input.get("alerts_only")),
        )
    if action in ("runs", "export_logs"):
        from visionharness.core.workflow_runs import export_logs, list_runs

        rule_id = tool_input.get("rule_id")
        if action == "export_logs":
            if not rule_id:
                return {"error": "Provide the rule_id whose workflow logs should be exported."}
            result = export_logs(session_id, rule_id, tool_input.get("filename") or "workflow-logs.csv")
            return result if "error" in result else {"status": "exported", **result}
        limit = max(1, min(100, int(tool_input.get("limit") or 10)))
        return {"status": "ok", "session_id": session_id, "runs": list_runs(session_id, rule_id, limit)}

    worker = LiveStreamRegistry.get(session_id)
    if not worker:
        return {"error": f"No active live stream for session '{session_id}'. Connect a camera first."}
    if draft_id and action == "add":
        existing = next((rule for rule in worker.list_alert_rules() if rule["rule_id"] == tool_input["rule_id"]), None)
        if existing:
            return {"status": "already_armed", "session_id": session_id, "rule": existing}

    if action == "clear":
        worker.clear_alert_rule()
        return {"status": "cleared", "session_id": session_id}
    if action == "list":
        rules = worker.list_alert_rules()
        return {"status": "ok", "session_id": session_id, "count": len(rules), "rules": rules}
    if action == "remove":
        rid = (tool_input.get("rule_id") or "").strip()
        if not rid:
            return {"error": "rule_id is required when action='remove'."}
        removed = worker.remove_alert_rule(rid)
        return {"status": "removed" if removed else "not_found", "rule_id": rid, "rules": worker.list_alert_rules()}

    if action not in ("set", "add", "validate", "preview"):
        return {"error": f"Unsupported alert rule action '{action}'."}

    if tool_input.get("pipeline") and (
        tool_input.get("per_track") or tool_input.get("line_trigger")
    ) and not tool_input.get("classes"):
        return {
            "error": "An object pipeline requires explicit trigger classes. Supply the classes of the objects whose crops should enter the pipeline.",
            "active_classes": worker.spec.detector.classes,
        }
    classes = tool_input.get("classes") or worker.spec.detector.classes
    if isinstance(classes, str):
        classes = [c.strip() for c in classes.split(",") if c.strip()]
    if not isinstance(classes, list) or not all(isinstance(name, str) for name in classes):
        return {"error": "classes must be a list of class names."}
    classes = list(dict.fromkeys(name.strip().lower() for name in classes if name.strip()))
    if not classes:
        return {"error": "Specify the object classes this rule should monitor."}
    cooldown_sec = float(tool_input.get("cooldown_sec", 10.0))
    label = tool_input.get("label") or f"Alert on {', '.join(classes)}"
    min_confidence = float(tool_input.get("min_confidence") or 0.55)
    min_consecutive_frames = int(tool_input.get("min_consecutive_frames") or 3)
    min_duration_sec = float(tool_input.get("min_duration_sec") or 0.0)
    max_alerts = tool_input.get("max_alerts")
    zone_only = bool(tool_input.get("zone_only", False))
    zone_name = tool_input.get("zone_name")
    line_trigger = tool_input.get("line_trigger")
    min_count = max(1, int(tool_input.get("min_count") or 1))
    alert_on_absence = bool(tool_input.get("alert_on_absence", False))
    active_hours = tool_input.get("active_hours")
    verify_prompt = tool_input.get("verify_prompt")
    record_clip = bool(tool_input.get("record_clip", True))
    unique_tracks_only = bool(tool_input.get("unique_tracks_only", False))
    require_overlap_class = tool_input.get("require_overlap_class")
    missing_overlap_class = tool_input.get("missing_overlap_class")
    read_text = bool(tool_input.get("read_text", False))
    ocr_exclude = tool_input.get("ocr_exclude")
    ocr_include = tool_input.get("ocr_include")
    horizontal_only = bool(tool_input.get("horizontal_only", False))
    reference_id = tool_input.get("reference_id")
    reference_threshold = tool_input.get("reference_threshold")
    pipeline = tool_input.get("pipeline")
    per_track = bool(tool_input.get("per_track", False))
    rule_id = tool_input.get("rule_id")
    append = action == "add"

    from visionharness.runtime.pipeline_runner import ACTION_TYPES, TRACK_STATE_TYPES, iter_pipeline_steps, validate_event_pipeline

    if pipeline is not None:
        error = validate_event_pipeline(pipeline)
        if error:
            return {"error": error}
    steps = list(iter_pipeline_steps(pipeline or []))
    step_types = {step["type"] for step in steps}
    requires_ocr = read_text or bool(ocr_include or ocr_exclude) or (not steps and any(
        keyword in name for name in classes for keyword in ("plate", "sign", "text", "label", "ocr")
    ))
    if per_track and (not steps or min_count != 1 or alert_on_absence):
        return {"error": "per_track requires a pipeline and an individual-object trigger."}
    if step_types & TRACK_STATE_TYPES and (not (per_track or line_trigger) or unique_tracks_only):
        return {"error": "Track memory requires repeated events for an individual track. Enable per_track or a line trigger and leave unique_tracks_only off."}
    if steps and requires_ocr:
        return {"error": "Use ocr_read inside the pipeline instead of combining it with inline OCR settings."}
    if active_hours is not None and (
        not isinstance(active_hours, dict)
        or any(not _parse_hhmm(active_hours.get(key)) for key in ("start", "end"))
    ):
        return {"error": "active_hours requires valid start and end times."}
    if steps and verify_prompt:
        return {"error": "Use a vlm_verify step for visual verification when you supply a pipeline."}
    if verify_prompt or "vlm_verify" in step_types:
        from visionharness.runtime.vlm_verifier import is_verifier_configured

        if not is_verifier_configured():
            return {"error": "Visual verification requires a configured Gemini or Anthropic vision provider."}
    if line_trigger:
        if line_trigger not in ("in", "out", "both"):
            return {"error": "line_trigger must be in, out, or both."}
        if not worker.line_zones:
            return {"error": "Draw a crossing line on this stream before arming a line-crossing rule."}
        if (requires_ocr or reference_id or zone_only or zone_name or alert_on_absence or horizontal_only
                or require_overlap_class or missing_overlap_class or min_duration_sec > 0 or min_count > 1):
            return {"error": "These inline filters cannot be combined with a line rule. Use explicit pipeline steps for OCR, crop detection, or reference matching."}
        if unique_tracks_only and not steps:
            return {"error": "Per-track deduplication on a line requires a per-crossing pipeline."}
    if zone_name:
        if zone_name.strip().lower() not in {name.lower() for name in worker.polygon_zone_names}:
            return {"error": f"Polygon zone '{zone_name}' does not exist on this stream."}
        zone_only = True
    if zone_only and not worker.polygon_zones:
        return {"error": "Draw a polygon zone on this stream before arming a zone-only rule."}

    active_classes = {name.strip().lower() for name in (worker.spec.detector.classes or [])}
    required_classes = set(classes)
    required_classes.update(
        name.strip().lower() for name in (require_overlap_class, missing_overlap_class) if name
    )
    if active_classes and required_classes - active_classes:
        return {"error": f"Enable these classes on the active detector first: {', '.join(sorted(required_classes - active_classes))}."}
    if line_trigger and not steps and set(classes) != active_classes:
        return {"error": "Crossing totals combine all enabled detector classes. Enable exactly the classes this line rule should count."}
    if worker.model is not None:
        names = worker.model.names
        available = {name.lower() for name in (names.values() if isinstance(names, dict) else names)}
        if required_classes - available:
            return {"error": f"The active model cannot detect: {', '.join(sorted(required_classes - available))}."}

    if requires_ocr or "ocr_read" in step_types:
        from visionharness.runtime.ocr_reader import is_ocr_available

        if not is_ocr_available():
            return {"error": "OCR is unavailable. Install or enable RapidOCR before arming this rule."}
    reference_ids = [step["reference_id"] for step in steps if step["type"] == "reference_match"]
    if reference_id:
        reference_ids.append(reference_id)
    if reference_ids:
        from visionharness.runtime.reference_matcher import load_reference_embedding

        for candidate in reference_ids:
            _, embedding = load_reference_embedding(candidate)
            if embedding is None:
                return {"error": f"Reference '{candidate}' is missing or unreadable."}
    for step in steps:
        if step["type"] != "crop_detect":
            continue
        model_name = step["model"].strip()
        if not (os.path.exists(model_name) or os.path.exists(os.path.join(MODELS_CACHE_DIR, model_name))):
            return {"error": f"Secondary detector '{model_name}' is unavailable locally. Download or select a compatible model first."}
        from visionharness.runtime.model_pool import ModelPool

        try:
            handle = ModelPool.acquire(model_name)
            with handle.infer_lock:
                names = handle.model.names
        except Exception as exc:
            return {"error": f"Could not load secondary detector '{model_name}': {exc}"}
        target_class = str(step.get("target_class") or "").strip().lower()
        available = {name.lower() for name in (names.values() if isinstance(names, dict) else names)}
        if target_class and target_class not in available:
            return {"error": f"Secondary detector '{model_name}' does not support class '{target_class}'."}

    output = {
        "destination": "Workflow runs" if step_types & ACTION_TYPES else "Alerts",
        "file_export": bool(step_types & {"log_event", "save_snapshot"}),
        "saves_screenshots": "save_snapshot" in step_types,
        "alert_possible": not (step_types & ACTION_TYPES) or "emit_alert" in step_types,
    }
    if action == "validate":
        return {"status": "validated", "session_id": session_id, "output": output}
    if action == "preview":
        if not steps:
            return {"error": "A pipeline is required to preview its steps."}
        return worker.preview_event_pipeline(pipeline, classes, object_crop=not alert_on_absence and min_count == 1)
    rule = worker.set_alert_rule(
        classes=classes,
        cooldown_sec=cooldown_sec,
        label=label,
        min_confidence=min_confidence,
        min_consecutive_frames=min_consecutive_frames,
        min_duration_sec=min_duration_sec,
        max_alerts=int(max_alerts) if max_alerts else None,
        zone_only=zone_only,
        zone_name=zone_name,
        line_trigger=line_trigger,
        min_count=min_count,
        alert_on_absence=alert_on_absence,
        active_hours=active_hours,
        verify_prompt=verify_prompt,
        record_clip=record_clip,
        unique_tracks_only=unique_tracks_only,
        require_overlap_class=require_overlap_class,
        missing_overlap_class=missing_overlap_class,
        read_text=read_text,
        ocr_exclude=ocr_exclude,
        ocr_include=ocr_include,
        horizontal_only=horizontal_only,
        reference_id=reference_id,
        reference_threshold=reference_threshold,
        pipeline=pipeline,
        per_track=per_track,
        append=append,
        rule_id=rule_id,
        notify=bool(tool_input.get("notify", True)),
    )
    if worker.spec:
        workspace["spec"] = worker.spec.model_dump()
    all_rules = worker.list_alert_rules()
    limitations = []
    if requires_ocr and "ocr_read" not in step_types:
        limitations.append("Built-in OCR reads generic text from the first matched object crop for an alert. It does not locate plates or read each vehicle separately.")
    return {
        "status": "armed",
        "session_id": session_id,
        "rule": rule,
        "total_rules": len(all_rules),
        "trigger_scope": "line_crossing" if line_trigger else "zone" if zone_only else "scene",
        "output": output,
        "limitations": limitations,
        "message": f"Alert '{rule['rule_id']}' armed for {rule['classes']} ({len(all_rules)} active rule(s)). No event has been verified by this call.",
    }


def _manage_references(tool_input: Dict[str, Any], workspace: Dict[str, Any]) -> Dict[str, Any]:
    from visionharness.runtime.reference_matcher import delete_reference, list_references, save_reference

    action = (tool_input.get("action") or "list").lower()
    if action == "list":
        refs = list_references()
        return {"status": "ok", "count": len(refs), "references": refs}
    if action == "delete":
        ref_id = (tool_input.get("ref_id") or "").strip()
        if not ref_id:
            return {"error": "ref_id is required for action='delete'."}
        return {"status": "deleted" if delete_reference(ref_id) else "not_found", "ref_id": ref_id}
    if action == "save_from_path":
        img_path = (tool_input.get("image_path") or "").strip()
        if not img_path or not os.path.isfile(img_path):
            return {"error": f"Image file not found: '{img_path}'."}
        with open(img_path, "rb") as f:
            raw = f.read()
        try:
            meta = save_reference(
                name=tool_input.get("name") or os.path.basename(img_path),
                image_bytes=raw,
                mode=tool_input.get("mode") or "appearance",
                classes=tool_input.get("classes") or ["person"],
            )
            return {"status": "saved", "reference": meta}
        except ValueError as exc:
            return {"error": str(exc)}
    return {"error": f"Unsupported action '{action}'."}


def _read_ocr(tool_input: Dict[str, Any], workspace: Dict[str, Any]) -> Dict[str, Any]:
    min_conf = float(tool_input.get("min_conf") or 0.45)
    image_path = (tool_input.get("image_path") or "").strip()
    if image_path:
        import cv2
        from visionharness.runtime.ocr_reader import is_ocr_available, read_text

        if not is_ocr_available():
            return {"error": "rapidocr-onnxruntime is not installed."}
        img = cv2.imread(image_path)
        if img is None:
            return {"error": f"Could not read image at '{image_path}'."}
        return {"status": "ok", "source": image_path, **read_text(img, min_conf=min_conf)}

    session_id = tool_input.get("session_id") or workspace.get("session_id") or "default_live"
    worker = LiveStreamRegistry.get(session_id)
    if not worker:
        return {"error": f"No active live stream for session '{session_id}'."}
    return {"status": "ok", "session_id": session_id, **worker.read_current_ocr(min_conf=min_conf)}


def _set_dashboard_cards(tool_input: Dict[str, Any], workspace: Dict[str, Any]) -> Dict[str, Any]:
    session_id = tool_input.get("session_id") or workspace.get("session_id") or "default_live"
    worker = LiveStreamRegistry.get(session_id)
    if not worker:
        return {"error": f"No active live stream for session '{session_id}'."}
    cards = tool_input.get("cards") or []
    saved = worker.set_dashboard_cards(cards)
    return {"status": "ok", "session_id": session_id, "count": len(saved), "cards": saved}


def _list_alerts(tool_input: Dict[str, Any], workspace: Dict[str, Any]) -> Dict[str, Any]:
    ocr_only = bool(tool_input.get("ocr_only", False))
    session_id = tool_input.get("session_id") or (workspace.get("session_id") if ocr_only else None)
    object_class = tool_input.get("object_class")
    limit = int(tool_input.get("limit") or 20)
    alerts = store_list_alerts(session_id=session_id, object_class=object_class, limit=limit,
                              rule_id=tool_input.get("rule_id"), ocr_only=ocr_only)
    return {"status": "success", "count": len(alerts), "alerts": alerts}


def _query_events(tool_input: Dict[str, Any], workspace: Dict[str, Any]) -> Dict[str, Any]:
    return store_query_events(
        session_id=tool_input.get("session_id") or workspace.get("session_id"),
        event_type=tool_input.get("event_type"),
        object_class=tool_input.get("object_class"),
        start_time=tool_input.get("start_time"),
        end_time=tool_input.get("end_time"),
    )


def _search_roboflow_models(tool_input: Dict[str, Any], workspace: Dict[str, Any]) -> Dict[str, Any]:
    from visionharness.runtime.roboflow_hub import get_roboflow_api_key, search_roboflow_models

    query = tool_input.get("query") or "yolo"
    limit = int(tool_input.get("limit") or 8)
    results = search_roboflow_models(query=query, limit=limit)
    return {
        "status": "ok",
        "query": query,
        "roboflow_key_configured": bool(get_roboflow_api_key()),
        "results": results,
    }


def _search_hf_models(tool_input: Dict[str, Any], workspace: Dict[str, Any]) -> Dict[str, Any]:
    query = tool_input.get("query") or "yolo"
    limit = int(tool_input.get("limit") or 6)
    res = search_hf_yolo_models(query=query, limit=limit)
    if "system_profile" not in res:
        res["system_profile"] = get_system_profile()
    res["cached_models"] = list_cached_models()
    res["yolo_world_fallback"] = "yolov8s-worldv2.pt"
    return res


def _load_custom_model(tool_input: Dict[str, Any], workspace: Dict[str, Any]) -> Dict[str, Any]:
    mode = (tool_input.get("mode") or "huggingface").lower()
    session_id = tool_input.get("session_id") or workspace.get("session_id") or "default_live"
    classes = tool_input.get("classes")
    if isinstance(classes, str):
        classes = [c.strip() for c in classes.split(",") if c.strip()]

    download_info: Dict[str, Any] = {}
    compatibility: Dict[str, Any] = {}
    if mode == "yolo_world":
        local_path = "yolov8s-worldv2.pt"
        if not classes:
            return {"error": "classes list is required when mode='yolo_world' (e.g. ['hard hat', 'forklift'])."}
        compatibility = check_model_compatibility(
            filename=local_path,
            size_mb=26.0,
            mode="yolo_world",
        )
        if not compatibility["compatible"]:
            return {
                "status": "incompatible",
                "mode": mode,
                "model": local_path,
                "error": "; ".join(compatibility["blockers"]),
                "compatibility": compatibility,
            }
    elif mode == "roboflow":
        from visionharness.runtime.roboflow_hub import download_roboflow_weights

        rf_ws = (tool_input.get("rf_workspace") or "").strip()
        rf_proj = (tool_input.get("rf_project") or "").strip()
        rf_ver = int(tool_input.get("rf_version") or 1)
        if not rf_ws or not rf_proj:
            return {"error": "rf_workspace and rf_project are required when mode='roboflow'."}
        try:
            dl = download_roboflow_weights(rf_ws, rf_proj, version=rf_ver)
            local_path = dl["path"]
            download_info = dl
        except Exception as exc:
            return {"error": str(exc)}
    elif mode == "local":
        local_path = (tool_input.get("local_path") or "").strip()
        if not local_path or not os.path.exists(local_path):
            return {"error": f"Local model file '{local_path}' not found."}
        local_mb = round(os.path.getsize(local_path) / (1024 * 1024), 2)
        compatibility = check_model_compatibility(
            filename=local_path,
            size_mb=local_mb,
            mode="local",
        )
        if not compatibility["compatible"]:
            return {
                "status": "incompatible",
                "mode": mode,
                "model": local_path,
                "error": "; ".join(compatibility["blockers"]),
                "compatibility": compatibility,
            }
    else:
        repo_id = (tool_input.get("repo_id") or "").strip()
        if not repo_id:
            return {"error": "repo_id is required when mode='huggingface'."}
        download_info = download_hf_model(repo_id=repo_id, filename=tool_input.get("filename"))
        if download_info.get("status") in ("error", "incompatible"):
            return download_info
        local_path = download_info["local_path"]
        compatibility = download_info.get("compatibility") or {}

    if tool_input.get("activate") is False:
        if mode == "yolo_world":
            return {"error": "YOLO-World needs live prompts. Choose a trained local or hub model for crop_detect."}
        return {"status": "cached", "model": local_path, "mode": mode, "compatibility": compatibility}

    worker = LiveStreamRegistry.get(session_id)
    if worker:
        try:
            swap = worker.hot_swap_model(local_path, classes=classes)
        except Exception as exc:
            # Evict corrupted HF cache files so future retries re-download cleanly
            if mode == "huggingface" and local_path and os.path.exists(local_path):
                try:
                    os.remove(local_path)
                except Exception:
                    pass
            return {
                "status": "error",
                "mode": mode,
                "model": local_path,
                "error": f"Failed to load model '{local_path}': {exc}",
                **({"compatibility": compatibility} if compatibility else {}),
                **({"download": download_info} if download_info else {}),
            }
        if worker.spec:
            workspace["spec"] = worker.spec.model_dump()
        return {
            **swap,
            "mode": mode,
            "session_id": session_id,
            **({"compatibility": compatibility} if compatibility else {}),
            **({"download": download_info} if download_info else {}),
        }

    spec = dict(workspace.get("spec") or {"id": f"live_{session_id}", "detector": {}})
    det = dict(spec.get("detector") or {})
    det["model"] = local_path
    if classes:
        det["classes"] = classes
    spec["detector"] = det
    workspace["spec"] = spec
    return {
        "status": "ready",
        "mode": mode,
        "model": local_path,
        "classes": classes or [],
        "message": "Model cached and staged in workspace spec. Connect a live stream to start inference.",
        **({"compatibility": compatibility} if compatibility else {}),
        **({"download": download_info} if download_info else {}),
    }


def _inspect_live_frame(tool_input: Dict[str, Any], workspace: Dict[str, Any]) -> Dict[str, Any]:
    """Capture the current live stream frame and analyze it with a VLM to guide workflow routing."""
    import cv2
    from visionharness.runtime.vlm_verifier import analyze_live_scene

    session_id = tool_input.get("session_id") or workspace.get("session_id") or "default_live"
    goal = (tool_input.get("goal") or "").strip()
    worker = LiveStreamRegistry.get(session_id)
    if not worker:
        return {"error": f"No active live stream for session '{session_id}'. Ask the user to connect a camera or Share Tab first."}

    frame = None
    with worker.lock:
        if worker.last_raw_frame is not None:
            frame = worker.last_raw_frame.copy()
    if frame is None:
        frame = worker.connect_and_capture_snapshot()
    if frame is None:
        return {"error": "Live stream has not produced a frame yet. Wait a moment and retry."}

    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        return {"error": "Failed to encode live frame to JPEG."}

    analysis = analyze_live_scene(buf.tobytes(), goal=goal)
    analysis["session_id"] = session_id
    analysis["telemetry"] = worker.get_telemetry()
    return analysis


def _manage_models(tool_input: Dict[str, Any], workspace: Dict[str, Any]) -> Dict[str, Any]:
    """List downloaded & popular models, download a model with progress, or delete one."""
    from visionharness.server import list_models_inventory, delete_model_endpoint

    action = (tool_input.get("action") or "list").lower()
    if action == "list":
        return list_models_inventory()

    if action == "download":
        model_name = (tool_input.get("model") or "").strip()
        if not model_name:
            return {"error": "model filename is required for action='download' (e.g. 'yolo11s.pt')."}
        res = download_ultralytics_model(model_name)
        if res.get("status") in ("downloaded", "already_downloaded") and tool_input.get("activate", True):
            session_id = tool_input.get("session_id") or workspace.get("session_id") or "default_live"
            worker = LiveStreamRegistry.get(session_id)
            classes = tool_input.get("classes")
            if isinstance(classes, str):
                classes = [c.strip() for c in classes.split(",") if c.strip()]
            if worker:
                swap = worker.hot_swap_model(res["local_path"], classes=classes)
                res["activated"] = swap
                if worker.spec:
                    workspace["spec"] = worker.spec.model_dump()
        return res

    if action == "delete":
        model_name = (tool_input.get("model") or "").strip()
        if not model_name:
            return {"error": "model filename is required for action='delete'."}
        return delete_model_endpoint(model_name)

    return {"error": f"Unsupported manage_models action '{action}'. Use: list, download, delete."}


def execute_vision_tool(tool_name: str, tool_input: Dict[str, Any], workspace: Dict[str, Any]) -> Dict[str, Any]:
    """Dispatch any VisionOps tool and return a JSON-serializable result dict."""
    if tool_name in LEGACY_TOOLS:
        return execute_legacy_tool(tool_name, tool_input, workspace)
    if tool_name == "inspect_live_frame":
        return _inspect_live_frame(tool_input, workspace)
    if tool_name == "manage_models":
        return _manage_models(tool_input, workspace)
    if tool_name == "inspect_video_metadata":
        return _inspect_video_metadata(tool_input, workspace)
    if tool_name == "extract_frame":
        return _extract_frame(tool_input, workspace)
    if tool_name == "manage_live_stream":
        return _manage_live_stream(tool_input, workspace)
    if tool_name == "discover_cameras":
        return _discover_cameras(tool_input, workspace)
    if tool_name == "connect_camera_auto":
        return _connect_camera_auto(tool_input, workspace)
    if tool_name == "set_alert_rule":
        return _set_alert_rule(tool_input, workspace)
    if tool_name == "read_ocr":
        return _read_ocr(tool_input, workspace)
    if tool_name == "manage_references":
        return _manage_references(tool_input, workspace)
    if tool_name == "set_dashboard_cards":
        return _set_dashboard_cards(tool_input, workspace)
    if tool_name == "list_alerts":
        return _list_alerts(tool_input, workspace)
    if tool_name == "query_events":
        return _query_events(tool_input, workspace)
    if tool_name == "search_hf_models":
        return _search_hf_models(tool_input, workspace)
    if tool_name == "search_roboflow_models":
        return _search_roboflow_models(tool_input, workspace)
    if tool_name == "load_custom_model":
        return _load_custom_model(tool_input, workspace)
    if tool_name == "send_whatsapp_alert":
        return _send_whatsapp_alert(tool_input, workspace)
    if tool_name == "manage_workflows":
        return _manage_workflows(tool_input, workspace)
    return {"error": f"Unknown tool: '{tool_name}'"}
