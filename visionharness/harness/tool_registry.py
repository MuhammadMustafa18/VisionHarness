"""Native ToolRegistry registering all VisionOps tools with schema validation and timing."""

import time
from typing import Any, Dict, List, Optional

from visionharness.harness.types import ToolCall, ToolResult, ToolSpec


def _default_executor(tool_name: str, tool_input: Dict[str, Any], workspace: Dict[str, Any]) -> Dict[str, Any]:
    from visionharness.agent.tools import execute_vision_tool
    return execute_vision_tool(tool_name, tool_input, workspace)


class ToolRegistry:
    """Central registry and executor for all VisionOps domain tools."""

    def __init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {}
        self._register_default_tools()

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> Optional[ToolSpec]:
        return self._tools.get(name)

    def list_tool_names(self) -> List[str]:
        return list(self._tools.keys())

    def to_anthropic_tools(self) -> List[Dict[str, Any]]:
        return [spec.to_anthropic_dict() for spec in self._tools.values()]

    def execute(self, call: ToolCall, workspace: Dict[str, Any]) -> ToolResult:
        """Validate required fields, execute tool handler, measure timing, and trap errors."""
        spec = self._tools.get(call.name)
        if not spec:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                output={"error": f"Unknown tool '{call.name}'. Available tools: {', '.join(self.list_tool_names())}"},
                duration_ms=0.0,
                is_error=True,
            )

        args = call.input if isinstance(call.input, dict) else {}
        missing = [f for f in spec.required_fields if args.get(f) in (None, "")]
        if missing:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                output={"error": f"Missing required parameter(s) for '{call.name}': {', '.join(missing)}"},
                duration_ms=0.0,
                is_error=True,
            )

        t0 = time.perf_counter()
        try:
            output = spec.handler(call.name, args, workspace)
            if not isinstance(output, dict):
                output = {"result": output}
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            is_err = bool(output.get("error")) or output.get("status") in ("error", "failed", "incompatible", "not_found")
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                output=output,
                duration_ms=elapsed,
                is_error=is_err,
            )
        except Exception as exc:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                output={"error": f"Tool '{call.name}' raised {type(exc).__name__}: {exc}"},
                duration_ms=elapsed,
                is_error=True,
            )

    def _register_default_tools(self) -> None:
        specs = [
            ToolSpec(
                name="discover_cameras",
                description="Auto-discover IP/CCTV cameras on the local Wi-Fi/LAN using ONVIF WS-Discovery and port scanning (554, 8080, 8554). Call when the user asks to find or scan for cameras.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "timeout_sec": {"type": "number", "description": "ONVIF discovery timeout in seconds (default 1.8)"},
                        "scan_subnet": {"type": "boolean", "description": "Also scan local /24 subnet for camera ports (default true)"},
                    },
                },
                handler=_default_executor,
            ),
            ToolSpec(
                name="connect_camera_auto",
                description="Automatically probe common RTSP/HTTP paths for a camera IP (with optional brand, username, password) and connect the live stream on the first working URL.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "ip": {"type": "string", "description": "Camera IP address on the local network (e.g. 192.168.1.42)"},
                        "username": {"type": "string", "description": "Camera username (e.g. admin)"},
                        "password": {"type": "string", "description": "Camera password"},
                        "brand": {
                            "type": "string",
                            "enum": ["auto", "hikvision", "dahua", "tapo", "reolink", "ipwebcam", "generic"],
                            "description": "Camera brand hint",
                        },
                        "session_id": {"type": "string", "description": "Optional live stream session ID"},
                    },
                    "required": ["ip"],
                },
                required_fields=["ip"],
                handler=_default_executor,
            ),
            ToolSpec(
                name="manage_live_stream",
                description="Connect, fetch real-time telemetry (fps, active_tracks, unique_tracks, detector_classes, in_count, out_count, total_entered, current_inside), update WorkflowSpec, or stop a live RTSP/IP/tab-share stream.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["telemetry", "status", "connect", "update_spec", "stop"],
                            "description": "Action to perform on the live stream",
                        },
                        "session_id": {"type": "string", "description": "Live stream session ID"},
                        "stream_url": {"type": "string", "description": "RTSP, HTTP-MJPEG URL, or webcam index ('0')"},
                        "spec": {"type": "object", "description": "Partial or full WorkflowSpec for update_spec"},
                        "classes": {"type": "array", "items": {"type": "string"}, "description": "For update_spec, replace the detector class list while keeping other settings. Supply either classes or spec."},
                    },
                    "required": ["action"],
                },
                required_fields=["action"],
                handler=_default_executor,
            ),
            ToolSpec(
                name="set_alert_rule",
                description="Validate, preview, arm, and inspect live CCTV workflows and alert rules.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["set", "add", "remove", "list", "clear", "validate", "preview", "runs", "export_logs", "export_report", "save_draft", "get_draft"], "description": "validate checks prerequisites; preview samples pipeline steps; add arms alongside existing rules; set replaces rules; runs reads traces and logs; export_report generates a downloadable report; export_logs creates a CSV; save_draft stores a plan and get_draft retrieves it."},
                        "draft_id": {"type": "string", "description": "Saved configuration for get_draft, validate, preview, or add."},
                        "limit": {"type": "integer", "description": "Number of recent runs to return (default 10, max 100)."},
                        "filename": {"type": "string", "description": "For export_report, provide a basename with .xlsx, .docx, .md, .txt, or .csv. DOCX embeds saved screenshots."},
                        "start_date": {"type": "string", "description": "First local calendar day to export (YYYY-MM-DD, inclusive)."},
                        "end_date": {"type": "string", "description": "Last local calendar day to export (YYYY-MM-DD, inclusive)."},
                        "ocr_only": {"type": "boolean", "description": "Export only records with OCR text."},
                        "alerts_only": {"type": "boolean", "description": "Export only events that created an alert."},
                        "rule_id": {"type": "string", "description": "Optional rule ID (required when action='remove')"},
                        "classes": {"type": "array", "items": {"type": "string"}, "description": "Explicit trigger object classes for per-track or crossing pipelines, such as ['car'] for a vehicle crop pipeline."},
                        "cooldown_sec": {"type": "number", "description": "Minimum seconds between alerts (default 10)"},
                        "min_confidence": {"type": "number", "description": "Minimum detection confidence 0.1-0.99 (default 0.55)"},
                        "min_consecutive_frames": {"type": "integer", "description": "Consecutive frames required before firing alert (default 3)"},
                        "min_duration_sec": {"type": "number", "description": "Per-track dwell time in seconds an individual tracked object must remain visible/in-zone before alerting (e.g. 10 for loitering)"},
                        "max_alerts": {"type": "integer", "description": "Optional max alerts to fire before auto-disarming (e.g. 5 for 'first 5 people')"},
                        "zone_only": {"type": "boolean", "description": "If true, only trigger alerts for objects inside any drawn polygon zone"},
                        "zone_name": {"type": "string", "description": "Bind this rule specifically to a named polygon zone (e.g. 'entrance', 'server_room')"},
                        "line_trigger": {"type": "string", "enum": ["in", "out", "both"], "description": "Trigger alert on directional line crossing ('in', 'out', or 'both')"},
                        "min_count": {"type": "integer", "description": "Minimum simultaneous matching objects required to trigger (default 1, e.g. 4 for '4+ people')"},
                        "alert_on_absence": {"type": "boolean", "description": "If true, trigger when matching objects are ABSENT / below min_count (e.g. 'no person for 20s')"},
                        "active_hours": {
                            "type": "object",
                            "description": "Optional schedule window when alerts are active, e.g. {'start': '22:00', 'end': '06:00'} for after-hours",
                            "properties": {
                                "start": {"type": "string", "description": "Start time (e.g. '22:00' or '10:00 PM')"},
                                "end": {"type": "string", "description": "End time (e.g. '06:00' or '6:00 AM')"},
                            },
                        },
                        "verify_prompt": {"type": "string", "description": "Optional two-stage VLM verification question to filter false positives before firing (e.g. 'Is a person actually climbing the fence or missing a hard hat?')"},
                        "record_clip": {"type": "boolean", "description": "If true (default), record a ~14s pre+post event MP4 clip alongside the alert snapshot"},
                        "unique_tracks_only": {"type": "boolean", "description": "If true, fire at most once per unique tracked object ID (prevents repeat alerts on the same stationary person/object)"},
                        "per_track": {"type": "boolean", "description": "Run a separate pipeline for each eligible track at scene or zone presence, with optional dwell. Line pipelines already run per crossing track."},
                        "require_overlap_class": {"type": "string", "description": "Box-in-box pairing: only match primary class if a box of this class overlaps it (e.g. 'bicycle')"},
                        "missing_overlap_class": {"type": "string", "description": "Box-in-box negative pairing: only match primary class if NO box of this class overlaps it (e.g. 'helmet' on 'person')"},
                        "read_text": {"type": "boolean", "description": "Run generic OCR on the first matched object crop for an alert. Does not locate license plates, read each track separately, or write a file."},
                        "notify": {"type": "boolean", "description": "Set false to keep alert records local without sending a notification."},
                        "ocr_exclude": {"type": "array", "items": {"type": "string"}, "description": "Optional allowlist strings to skip alerting on (e.g. known plates ['LEA-123', 'LHR-456'])"},
                        "ocr_include": {"type": "array", "items": {"type": "string"}, "description": "Optional watchlist strings: only fire alert if OCR text matches one of these"},
                        "horizontal_only": {"type": "boolean", "description": "If true, only match objects whose bounding box is wider than tall (width/height >= 1.15) for fall / man-down detection (combine with min_duration_sec)"},
                        "reference_id": {"type": "string", "description": "Optional saved reference photo ID (e.g. 'ref_abc123') for 'Find This' face or appearance matching"},
                        "reference_threshold": {"type": "number", "description": "Optional cosine similarity threshold (default ~0.52 face, ~0.62 appearance)"},
                        "pipeline": {
                            "type": "array",
                            "description": "Ordered steps: vlm_verify(prompt,use_crop?), crop_detect(model,target_class?,conf?,require_match?), ocr_read(min_conf?,include?,exclude?), reference_match(reference_id,threshold?), update_card(id?,title?,value_template?,status?,subtitle?), if(field,op,value,then,else?), log_event(label?), save_snapshot(source?: frame or crop), emit_alert, remember(key), if_recent(key,seconds,then,else?). Track memory requires recurring per-track events. Text fields ocr_text/vlm_reason support eq/contains; numeric count/ref_score/ocr_confidence support eq/gte/lte; boolean crop_detected supports eq. Explicit actions anywhere disable implicit alerts.",
                            "items": {
                                "type": "object",
                                "properties": {"type": {"type": "string", "enum": [
                                    "vlm_verify", "crop_detect", "ocr_read", "reference_match", "update_card",
                                    "if", "log_event", "emit_alert", "remember", "if_recent", "save_snapshot",
                                ]}},
                                "required": ["type"],
                            },
                        },
                        "label": {"type": "string", "description": "Human-readable rule label"},
                        "session_id": {"type": "string", "description": "Optional live stream session ID"},
                    },
                },
                handler=_default_executor,
            ),
            ToolSpec(
                name="manage_references",
                description="List, delete, or save visual reference photos (face or appearance) for 'Find This' matching on live streams.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["list", "delete", "save_from_path"], "description": "Action to perform"},
                        "ref_id": {"type": "string", "description": "Reference ID (for delete)"},
                        "image_path": {"type": "string", "description": "Local image path (for save_from_path)"},
                        "name": {"type": "string", "description": "Friendly name, e.g. 'Watchman Ali' or 'Red Backpack'"},
                        "mode": {"type": "string", "enum": ["appearance", "face"], "description": "'face' for passport/front-facing photos, 'appearance' for full-body/car/object"},
                        "classes": {"type": "array", "items": {"type": "string"}, "description": "Target YOLO classes, e.g. ['person'] or ['car']"},
                    },
                    "required": ["action"],
                },
                handler=_default_executor,
            ),
            ToolSpec(
                name="read_ocr",
                description="Run on-demand RapidOCR text extraction on the active live stream frame or an image file path (e.g. read a license plate, sign, meter, or label right now).",
                input_schema={
                    "type": "object",
                    "properties": {
                        "session_id": {"type": "string", "description": "Optional live stream session ID"},
                        "image_path": {"type": "string", "description": "Optional local image path instead of live stream frame"},
                        "min_conf": {"type": "number", "description": "Minimum OCR confidence 0.1-0.99 (default 0.45)"},
                    },
                },
                handler=_default_executor,
            ),
            ToolSpec(
                name="set_dashboard_cards",
                description="Pin, update, or clear custom Liquid Glass telemetry cards below the live CCTV stream canvas (never covering the video) for any user-requested metric.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "session_id": {"type": "string", "description": "Optional live stream session ID"},
                        "cards": {
                            "type": "array",
                            "description": "List of cards to display below the stream (pass [] to clear)",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string"},
                                    "title": {"type": "string"},
                                    "value": {"type": "string"},
                                    "status": {"type": "string"},
                                    "subtitle": {"type": "string"},
                                },
                            },
                        },
                    },
                    "required": ["cards"],
                },
                handler=_default_executor,
            ),
            ToolSpec(
                name="list_alerts",
                description="List recent real-time detection alerts (with timestamps, classes, counts, and screenshot URLs), optionally filtered by session_id or object_class.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "session_id": {"type": "string", "description": "Filter by stream session ID"},
                        "object_class": {"type": "string", "description": "Filter by detected class, e.g. 'person'"},
                        "limit": {"type": "integer", "description": "Max alerts to return (default 20)"},
                        "rule_id": {"type": "string", "description": "Filter by alert rule ID"},
                        "ocr_only": {"type": "boolean", "description": "Return only successful OCR records from the selected or active stream"},
                    },
                },
                handler=_default_executor,
            ),
            ToolSpec(
                name="query_events",
                description="Query timestamped live crossing/detection events (new_track, line_in, line_out) within an optional time window (e.g. end_time='4:55 PM') and optional object_class.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "object_class": {"type": "string", "description": "Filter by COCO class, e.g. 'bottle', 'person', 'car'"},
                        "event_type": {"type": "string", "enum": ["new_track", "line_in", "line_out"]},
                        "start_time": {"type": "string", "description": "Optional start time, e.g. '2:00 PM' or '14:00'"},
                        "end_time": {"type": "string", "description": "Optional end time, e.g. '4:55 PM' or '16:55'"},
                        "session_id": {"type": "string", "description": "Optional stream session ID"},
                    },
                },
                handler=_default_executor,
            ),
            ToolSpec(
                name="vlm_ground_scene",
                description="Inspect sample frames from video footage using VLM to ground scene perspective, observe objects, and propose spatial polygon zones or crossing lines. Call at most once per video.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "video_path": {"type": "string", "description": "Path to the video file"},
                        "goal": {"type": "string", "description": "User tracking objective"},
                    },
                },
                handler=_default_executor,
            ),
            ToolSpec(
                name="get_scene_grounding",
                description="Retrieve previously grounded scene analysis (detected objects, proposed zones/lines, perspective) for the active session without re-running VLM.",
                input_schema={"type": "object", "properties": {}},
                handler=_default_executor,
            ),
            ToolSpec(
                name="open_geometry_editor",
                description="Open or display the interactive visual geometry editor directly on the video in the user's interface.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "video_path": {"type": "string", "description": "Path to the video footage"},
                        "geometry_type": {"type": "string", "enum": ["polygon", "line"]},
                        "proposed_zones": {"type": "array", "items": {"type": "object"}, "description": "Optional polygon zones to pre-populate"},
                    },
                },
                handler=_default_executor,
            ),
            ToolSpec(
                name="get_geometry_history",
                description="Query current geometry coordinates, original VLM proposal, and user edit history diff for the active video.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "target": {"type": "string", "description": "'current_geometry', 'edit_diff', or 'full_history'"},
                    },
                },
                handler=_default_executor,
            ),
            ToolSpec(
                name="search_hf_models",
                description="Search Hugging Face Hub for proven lightweight Ultralytics YOLO (.pt / .onnx) models by keyword (e.g. 'ppe', 'fire smoke', 'license plate', 'forklift', 'weapon') sorted by downloads. Use when the user asks to detect something outside the 80 COCO classes.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search keyword, e.g. 'ppe', 'fire smoke', 'license plate', 'forklift'"},
                        "limit": {"type": "integer", "description": "Max models to return (default 6)"},
                    },
                    "required": ["query"],
                },
                required_fields=["query"],
                handler=_default_executor,
            ),
            ToolSpec(
                name="search_roboflow_models",
                description="Search Roboflow Universe for pretrained YOLO detection models (e.g. 'license plate', 'apron', 'ppe', 'package defect'). Requires ROBOFLOW_API_KEY in Settings when downloading.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search keyword"},
                        "limit": {"type": "integer", "description": "Max projects to return (default 8)"},
                    },
                    "required": ["query"],
                },
                required_fields=["query"],
                handler=_default_executor,
            ),
            ToolSpec(
                name="load_custom_model",
                description="Download (if needed, max 150MB) and hot-swap a Hugging Face, Roboflow Universe, or local YOLO .pt/.onnx model OR open-vocabulary YOLO-World ('yolov8s-worldv2.pt') onto the active live stream.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "mode": {"type": "string", "enum": ["huggingface", "roboflow", "yolo_world", "local"], "description": "'huggingface', 'roboflow', 'yolo_world', or 'local'"},
                        "repo_id": {"type": "string", "description": "Hugging Face repo ID when mode='huggingface'"},
                        "rf_workspace": {"type": "string", "description": "Roboflow workspace slug when mode='roboflow'"},
                        "rf_project": {"type": "string", "description": "Roboflow project slug when mode='roboflow'"},
                        "rf_version": {"type": "integer", "description": "Roboflow project version (default 1)"},
                        "filename": {"type": "string", "description": "Optional specific .pt/.onnx filename inside the HF repo"},
                        "local_path": {"type": "string", "description": "Local model path when mode='local'"},
                        "activate": {"type": "boolean", "description": "Set false to cache or resolve weights for a secondary crop detector without replacing the live model."},
                        "classes": {"type": "array", "items": {"type": "string"}, "description": "Target classes to detect (required for mode='yolo_world', optional filter for huggingface)"},
                        "session_id": {"type": "string", "description": "Optional live stream session ID"},
                    },
                    "required": ["mode"],
                },
                required_fields=["mode"],
                handler=_default_executor,
            ),
            ToolSpec(
                name="search_components",
                description="Search verified computer vision modules (YOLO detectors, ByteTrack/BoT-SORT trackers, supervision annotators).",
                input_schema={
                    "type": "object",
                    "properties": {
                        "category": {"type": "string", "description": "detector, tracker, filter, or sink"},
                        "query": {"type": "string", "description": "Search keyword e.g. yolo, bytetrack"},
                    },
                },
                handler=_default_executor,
            ),
            ToolSpec(
                name="run_pipeline",
                description="Execute YOLO detection + ByteTrack tracking on the full video using the confirmed WorkflowSpec. Only call when user confirms or asks to run.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "video_path": {"type": "string", "description": "Path to the video file"},
                        "spec": {"type": "object", "description": "WorkflowSpec configuration object"},
                    },
                },
                handler=_default_executor,
            ),
            ToolSpec(
                name="query_inference_results",
                description="Query prior offline pipeline execution metrics, counts, peak occupancy, zone analytics, and FPS for this workspace.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Metric to check, e.g. total_people, peak_occupancy, fps"},
                    },
                },
                handler=_default_executor,
            ),
            ToolSpec(
                name="inspect_video_metadata",
                description="Probe a video file's resolution, FPS, frame count, duration, codec, and file size.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "video_path": {"type": "string", "description": "Path to the video file"},
                    },
                },
                handler=_default_executor,
            ),
            ToolSpec(
                name="extract_frame",
                description="Extract a JPEG frame from a video at a given timestamp (seconds) or frame index.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "video_path": {"type": "string", "description": "Path to the video file"},
                        "timestamp_sec": {"type": "number", "description": "Timestamp in seconds"},
                        "frame_index": {"type": "integer", "description": "Exact frame index"},
                    },
                },
                handler=_default_executor,
            ),
            ToolSpec(
                name="inspect_live_frame",
                description="Capture the current live stream frame and inspect it with a VLM to classify the scene (dynamic_flow vs static_scene), observe objects, and recommend model/classes/line geometry.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "goal": {"type": "string", "description": "User's monitoring or counting goal"},
                        "session_id": {"type": "string", "description": "Optional live stream session ID"},
                    },
                },
                handler=_default_executor,
            ),
            ToolSpec(
                name="manage_models",
                description="Inspect downloaded & popular YOLO models with system disk/RAM macros, download a model when needed, or delete an unused model from disk.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["list", "download", "delete"]},
                        "model": {"type": "string", "description": "Model filename (e.g. 'yolo11s.pt', 'yolov8s-worldv2.pt') for download/delete"},
                        "classes": {"type": "array", "items": {"type": "string"}, "description": "Optional target classes to activate after download"},
                        "activate": {"type": "boolean", "description": "Hot-swap onto the active live stream after download (default true)"},
                    },
                    "required": ["action"],
                },
                required_fields=["action"],
                handler=_default_executor,
            ),
            ToolSpec(
                name="manage_workflows",
                description="List, load, or save reusable WorkflowSpec JSON files in the workflows directory.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["list", "get", "save"]},
                        "workflow_id": {"type": "string", "description": "Workflow ID for action='get'"},
                        "spec": {"type": "object", "description": "WorkflowSpec for action='save'"},
                    },
                    "required": ["action"],
                },
                required_fields=["action"],
                handler=_default_executor,
            ),
            ToolSpec(
                name="send_whatsapp_alert",
                description="Send a WhatsApp security notification (with optional snapshot image) via the local Baileys bridge.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "message": {"type": "string", "description": "Alert message text"},
                        "image_path": {"type": "string", "description": "Optional path to snapshot image"},
                        "to": {"type": "string", "description": "Optional recipient JID or phone number"},
                    },
                    "required": ["message"],
                },
                required_fields=["message"],
                handler=_default_executor,
            ),
        ]
        for spec in specs:
            self.register(spec)
