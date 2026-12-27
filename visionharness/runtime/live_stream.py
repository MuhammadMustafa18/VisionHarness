"""Live Stream Manager for VisionOps.

Handles continuous non-blocking frame ingestion from:
- Phone IP Camera apps (HTTP MJPEG e.g. http://192.168.1.X:8080/video)
- RTSP / ONVIF CCTV cameras (rtsp://...)
- Video files looped as synthetic live streams for testing
- Webcam devices (0, 1)

Runs background frame grabber threads to eliminate buffer lag,
manages live YOLOv8 + ByteTrack inference, and provides MJPEG video streaming
and telemetry feeds.
"""

import os
import time
import uuid
import datetime
import threading
from collections import deque
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Optional, Dict, Any, Generator, List, Literal
import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

from visionharness.core.spec import WorkflowSpec, Point2D
from visionharness.core.alert_store import add_alert, update_alert, ALERTS_DIR
from visionharness.core.event_log import log_event
from visionharness.core.live_state import (
    save_live_stream_state,
    update_live_alert_rule,
    update_live_alert_rules,
    update_live_stream_spec,
    remove_live_stream_state,
)
from visionharness.agent.grounding import ground_scene_with_vlm
from visionharness.runtime.model_pool import ModelPool, SharedModelHandle
from visionharness.runtime.preview_flow import MAX_REPLAY_FRAMES, PreviewOpticalFlow
from visionharness.runtime.vlm_verifier import verify_alert_frame
from visionharness.runtime.notifier import (
    dispatch_alert_notifications,
    dispatch_health_notification,
)


def _parse_hhmm(val: str) -> Optional[datetime.time]:
    s = str(val or "").strip().upper()
    for fmt in ("%H:%M", "%I:%M %p", "%I:%M%p", "%I %p", "%I%p"):
        try:
            return datetime.datetime.strptime(s, fmt).time()
        except ValueError:
            pass
    return None


def is_within_active_hours(active_hours: Optional[Dict[str, str]], now_time: Optional[datetime.time] = None) -> bool:
    """Return True if `now_time` falls inside `active_hours` (supports overnight wrap-around like 22:00-06:00)."""
    if not active_hours or not isinstance(active_hours, dict):
        return True
    start_t = _parse_hhmm(active_hours.get("start", ""))
    end_t = _parse_hhmm(active_hours.get("end", ""))
    if start_t is None or end_t is None:
        return False
    cur = now_time or datetime.datetime.now().time()
    if start_t <= end_t:
        return start_t <= cur <= end_t
    return cur >= start_t or cur <= end_t


@lru_cache(maxsize=512)
def _label_pixels(text: str, class_id: int) -> np.ndarray:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    padding = 4
    (width, height), baseline = cv2.getTextSize(text, font, scale, 1)
    pixels = np.empty((height + baseline + 2 * padding, width + 2 * padding, 3), dtype=np.uint8)
    pixels[:] = sv.ColorPalette.DEFAULT.by_idx(class_id).as_bgr()
    cv2.putText(pixels, text, (padding, padding + height), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return pixels


def _draw_detection_labels(frame: np.ndarray, detections: sv.Detections, labels: List[str]) -> None:
    height, width = frame.shape[:2]
    for index, (label, corner) in enumerate(zip(labels, detections.xyxy[:, :2].astype(int))):
        class_id = int(detections.class_id[index]) if detections.class_id is not None else 0
        pixels = _label_pixels(label, max(0, class_id))
        label_height, label_width = pixels.shape[:2]
        left = max(0, min(int(corner[0]), width - label_width))
        top = max(0, min(int(corner[1]) - label_height, height - label_height))
        visible_height = min(label_height, height - top)
        visible_width = min(label_width, width - left)
        frame[top : top + visible_height, left : left + visible_width] = pixels[:visible_height, :visible_width]


PreviewOverlayMode = Literal["off", "boxes", "full"]
PREVIEW_FPS_WINDOW_S = 3.0
PREVIEW_BUFFER_MAX_FRAMES = 120
PREVIEW_BUFFER_MARGIN_S = 0.25


@dataclass
class _PreviewTrackMotion:
    box: np.ndarray
    captured_at: float
    velocity: Optional[np.ndarray] = None
    horizon_s: float = 0.35


def _update_preview_motion(
    previous_tracks: Dict[int, _PreviewTrackMotion], detections: sv.Detections, captured_at: float
) -> Dict[int, _PreviewTrackMotion]:
    tracks: Dict[int, _PreviewTrackMotion] = {}
    if detections.tracker_id is None:
        return tracks

    for tracker_id, coords in zip(detections.tracker_id, detections.xyxy):
        track_id = int(tracker_id)
        track = _PreviewTrackMotion(coords.astype(np.float32, copy=True), captured_at)
        previous = previous_tracks.get(track_id)
        if previous is not None:
            interval = captured_at - previous.captured_at
            if 0.02 <= interval <= 1.25:
                velocity = (track.box - previous.box) / interval
                if previous.velocity is not None:
                    velocity = previous.velocity * 0.4 + velocity * 0.6
                track.velocity = velocity
                track.horizon_s = min(0.65, max(0.35, interval))
        tracks[track_id] = track
    return tracks


def _predict_preview_detections(
    detections: sv.Detections, tracks: Dict[int, _PreviewTrackMotion], captured_at: float, frame_at: float,
    flow_boxes: Optional[Dict[int, np.ndarray]] = None,
) -> sv.Detections:
    elapsed = frame_at - captured_at
    if elapsed <= 0.01 or detections.tracker_id is None or not (tracks or flow_boxes):
        return detections

    xyxy = detections.xyxy.astype(np.float32, copy=True)
    for index, tracker_id in enumerate(detections.tracker_id):
        track_id = int(tracker_id)
        if flow_boxes and track_id in flow_boxes:
            xyxy[index] = flow_boxes[track_id]
            continue
        track = tracks.get(track_id)
        if track is None or track.velocity is None or track.captured_at != captured_at:
            continue
        step = track.velocity * min(elapsed, track.horizon_s)
        predicted = xyxy[index] + step
        if predicted[2] <= predicted[0] or predicted[3] <= predicted[1]:
            predicted = xyxy[index] + np.tile((step[:2] + step[2:]) * 0.5, 2)
        xyxy[index] = predicted
    return sv.Detections(
        xyxy=xyxy, confidence=detections.confidence, class_id=detections.class_id,
        tracker_id=detections.tracker_id,
    )


class LiveCameraWorker:
    """Worker handling single live camera stream ingestion and real-time vision processing."""

    def __init__(self, session_id: str, stream_url: str, spec: Optional[WorkflowSpec] = None):
        self.session_id = session_id
        self.stream_url = stream_url
        self.spec = spec or WorkflowSpec(id=f"live_{session_id}")
        
        self.is_running = False
        self.is_connected = False
        self.last_raw_frame: Optional[np.ndarray] = None
        self.last_annotated_frame: Optional[np.ndarray] = None
        self.last_jpeg_bytes: Optional[bytes] = None
        self._frame_seq = 0
        self._last_processed_seq = -1
        self._last_displayed_seq = -1
        self._frame_event = threading.Event()
        self._display_event = threading.Event()
        self._preview_flow_event = threading.Event()
        self._preview_flow_thread: Optional[threading.Thread] = None
        self._preview_flow_boxes: Dict[int, Dict[int, np.ndarray]] = {}
        self._render_lock = threading.Lock()
        configured_imgsz = self.spec.metadata.get("live_imgsz") or os.getenv("VISIONHARNESS_LIVE_IMGSZ", "480")
        self.live_imgsz = self._normalize_imgsz(configured_imgsz)
        self.detect_stride = max(1, int(os.getenv("VISIONHARNESS_DETECT_STRIDE", "1")))
        self._stride_counter = 0
        self._last_detections: Optional[sv.Detections] = None
        self._last_inferred_frame: Optional[np.ndarray] = None
        self._last_inferred_seq = -1
        self._last_labels: List[str] = []
        self._last_det_ts: float = 0.0
        self._last_raw_frame_ts: float = 0.0
        self._frame_buffer: deque = deque(maxlen=PREVIEW_BUFFER_MAX_FRAMES)
        self._det_history: deque = deque(maxlen=16)
        self._display_delay_s: float = max(0.0, float(os.getenv("VISIONHARNESS_DISPLAY_DELAY_S", "1.0")))
        self._preview_tracks: Dict[int, _PreviewTrackMotion] = {}
        
        # Telemetry metrics
        self._preview_frame_times: deque[float] = deque()
        self.infer_fps = 0.0
        self._preview_timing_ms: Dict[str, float] = {}
        self.preview_overlay_mode: Optional[PreviewOverlayMode] = None
        self.preview_sync = False
        self.total_frames = 0
        self.active_tracks = 0
        self.total_entered = 0
        self.current_inside = 0
        self.peak_occupancy = 0
        self.in_count = 0
        self.out_count = 0
        self.unique_track_ids = set()
        
        # Thread control
        self.lock = threading.Lock()
        self._perf_lock = threading.Lock()
        self.grabber_thread: Optional[threading.Thread] = None
        self.inference_thread: Optional[threading.Thread] = None
        self.display_thread: Optional[threading.Thread] = None

        # Tracking state
        self.model: Optional[YOLO] = None
        self._model_handle: Optional[SharedModelHandle] = None
        self._loaded_model_name: str = ""
        self._live_trackers = []
        self._tracker_model_name = ""
        self._resolved_source: Any = None
        self._is_loopable_source: bool = False
        self._prev_motion_gray: Optional[np.ndarray] = None
        self._last_motion_ts: float = time.time()
        self.motion_skipped_frames: int = 0
        self._nvr_recorder = None
        self.tracker = None
        self.polygon_zones = []
        self.polygon_zone_names: List[str] = []
        self.polygon_annotators = []
        self.line_zones = []
        self.line_annotators = []
        self.box_annotator = None
        self.trace_annotator = None
        self.zone_visitor_frames = {}
        self.last_wa_alert_time = 0.0
        self._zone_occupied_since: Optional[float] = None
        self._zone_empty_since: Optional[float] = None
        self.zone_dwell_sec: float = 0.0
        self.zone_absent_sec: float = 0.0
        self.last_ocr_text: str = ""
        self.last_ocr_ts: float = 0.0
        self.dashboard_cards: List[Dict[str, Any]] = []
        self._matched_ref_names: Dict[int, str] = {}

        # Pre-event JPEG ring buffer (~7s at ~5-6 fps = 40 frames) for 15s alert MP4 clips
        self._clip_ring: deque = deque(maxlen=40)
        self._last_ring_sample_time: float = 0.0

        # Camera health tracking
        self.last_frame_time: float = time.time()
        self.health_status: str = "connecting"
        self._offline_notified: bool = False

        # Multi-rule real-time alert engine (per-camera concurrent rules + per-track dwell state)
        self.alert_rules: List[Dict[str, Any]] = []
        self._rule_states: Dict[str, Dict[str, Any]] = {}

    @property
    def alert_rule(self) -> Optional[Dict[str, Any]]:
        """Backward-compatible accessor returning the first active alert rule, if any."""
        return self.alert_rules[0] if self.alert_rules else None

    def _new_rule_state(self) -> Dict[str, Any]:
        return {
            "last_alert_time": 0.0,
            "consecutive_hits": 0,
            "first_seen_time": None,
            "alerts_fired": 0,
            "track_first_seen": {},
            "track_last_seen": {},
            "track_alerted": set(),
            "verifying": False,
        }

    def _sync_detector_classes_from_rules(self) -> None:
        """Ensure YOLO detector classes cover the union of all armed alert rules."""
        if not self.spec or not self.spec.detector or not self.alert_rules:
            return
        union_classes: List[str] = []
        for r in self.alert_rules:
            for c in r.get("classes") or []:
                if c not in union_classes:
                    union_classes.append(c)
            for extra_key in ("require_overlap_class", "missing_overlap_class"):
                extra = r.get(extra_key)
                if extra and extra not in union_classes:
                    union_classes.append(extra)
        if union_classes:
            self.spec.detector.classes = union_classes

    def set_alert_rule(
        self,
        classes: list,
        cooldown_sec: float = 15.0,
        label: str = "",
        min_confidence: float = 0.55,
        min_consecutive_frames: int = 3,
        min_duration_sec: float = 0.0,
        max_alerts: Optional[int] = None,
        zone_only: bool = False,
        zone_name: Optional[str] = None,
        line_trigger: Optional[str] = None,
        min_count: int = 1,
        alert_on_absence: bool = False,
        active_hours: Optional[Dict[str, str]] = None,
        verify_prompt: Optional[str] = None,
        record_clip: bool = True,
        unique_tracks_only: bool = False,
        require_overlap_class: Optional[str] = None,
        missing_overlap_class: Optional[str] = None,
        read_text: bool = False,
        ocr_exclude: Optional[List[str]] = None,
        ocr_include: Optional[List[str]] = None,
        horizontal_only: bool = False,
        reference_id: Optional[str] = None,
        reference_threshold: Optional[float] = None,
        pipeline: Optional[List[Dict[str, Any]]] = None,
        per_track: bool = False,
        append: bool = False,
        rule_id: Optional[str] = None,
        notify: bool = True,
    ) -> Dict[str, Any]:
        """Arm a real-time object detection alert rule (replace all by default, or append=True for multi-rule)."""
        norm_classes = [str(c).strip().lower() for c in classes if str(c).strip()]
        auto_ocr = any(
            kw in cls_n for cls_n in norm_classes for kw in ("plate", "sign", "text", "label", "ocr")
        )
        norm_exclude = [str(x).strip().upper() for x in (ocr_exclude or []) if str(x).strip()]
        norm_include = [str(x).strip().upper() for x in (ocr_include or []) if str(x).strip()]
        lt = line_trigger.strip().lower() if isinstance(line_trigger, str) and line_trigger.strip() else None
        if lt not in ("in", "out", "both"):
            lt = None
        clean_zone = zone_name.strip() if isinstance(zone_name, str) and zone_name.strip() else None
        clean_verify = verify_prompt.strip() if isinstance(verify_prompt, str) and verify_prompt.strip() else None
        rid = (rule_id or "").strip() or f"rule_{uuid.uuid4().hex[:8]}"

        rule = {
            "rule_id": rid,
            "classes": norm_classes,
            "cooldown_sec": max(2.0, float(cooldown_sec)),
            "label": label or f"Alert on {', '.join(norm_classes)}",
            "min_confidence": max(0.1, min(0.99, float(min_confidence))),
            "min_consecutive_frames": max(1, int(min_consecutive_frames)),
            "min_duration_sec": max(0.0, float(min_duration_sec)),
            "max_alerts": int(max_alerts) if max_alerts and int(max_alerts) > 0 else None,
            "zone_only": bool(zone_only) or bool(clean_zone),
            "zone_name": clean_zone,
            "line_trigger": lt,
            "min_count": max(1, int(min_count)),
            "alert_on_absence": bool(alert_on_absence),
            "active_hours": active_hours if isinstance(active_hours, dict) and active_hours.get("start") and active_hours.get("end") else None,
            "verify_prompt": clean_verify,
            "record_clip": bool(record_clip),
            "unique_tracks_only": bool(unique_tracks_only),
            "require_overlap_class": require_overlap_class.strip().lower() if isinstance(require_overlap_class, str) and require_overlap_class.strip() else None,
            "missing_overlap_class": missing_overlap_class.strip().lower() if isinstance(missing_overlap_class, str) and missing_overlap_class.strip() else None,
            "read_text": not pipeline and (bool(read_text) or auto_ocr or bool(norm_exclude) or bool(norm_include)),
            "ocr_exclude": norm_exclude,
            "ocr_include": norm_include,
            "horizontal_only": bool(horizontal_only),
            "reference_id": reference_id.strip() if isinstance(reference_id, str) and reference_id.strip() else None,
            "reference_threshold": float(reference_threshold) if reference_threshold is not None else None,
            "pipeline": [dict(s) for s in (pipeline or []) if isinstance(s, dict)],
            "per_track": bool(per_track),
            "notify": bool(notify),
        }
        with self.lock:
            if not append:
                self.alert_rules = [rule]
                self._rule_states = {rid: self._new_rule_state()}
            else:
                self.alert_rules = [r for r in self.alert_rules if r.get("rule_id") != rid]
                self.alert_rules.append(rule)
                self._rule_states[rid] = self._new_rule_state()
            self._sync_detector_classes_from_rules()
            snapshot_rules = list(self.alert_rules)
        update_live_alert_rules(self.session_id, snapshot_rules)
        return rule

    def add_alert_rule(self, **kwargs) -> Dict[str, Any]:
        """Add a concurrent alert rule without removing existing rules on this camera."""
        kwargs["append"] = True
        return self.set_alert_rule(**kwargs)

    def remove_alert_rule(self, rule_id: str) -> bool:
        """Remove a single alert rule by rule_id."""
        with self.lock:
            before = len(self.alert_rules)
            self.alert_rules = [r for r in self.alert_rules if r.get("rule_id") != rule_id]
            self._rule_states.pop(rule_id, None)
            snapshot_rules = list(self.alert_rules)
            removed = len(self.alert_rules) < before
        if removed:
            update_live_alert_rules(self.session_id, snapshot_rules)
        return removed

    def list_alert_rules(self) -> List[Dict[str, Any]]:
        with self.lock:
            return list(self.alert_rules)

    def clear_alert_rule(self) -> None:
        with self.lock:
            self.alert_rules = []
            self._rule_states = {}
        update_live_alert_rules(self.session_id, [])

    @staticmethod
    def _is_youtube_url(url: str) -> bool:
        low = (url or "").strip().lower()
        return any(host in low for host in ("youtube.com/", "youtu.be/", "m.youtube.com/"))

    def _resolve_source(self, force: bool = False):
        """Resolve webcam index, RTSP/HTTP URL, local video, or YouTube URL (cached)."""
        if self._resolved_source is not None and not force:
            return self._resolved_source

        raw_url = str(self.stream_url or "").strip()
        if raw_url.isdigit():
            self._resolved_source = int(raw_url)
            self._is_loopable_source = False
            return self._resolved_source

        if os.path.exists(raw_url):
            self._resolved_source = raw_url
            self._is_loopable_source = True
            return self._resolved_source

        if self._is_youtube_url(raw_url):
            fmt = "bestvideo[ext=mp4][height<=720]/bestvideo[height<=720]/best[ext=mp4][height<=720]/best[height<=720]/best"
            try:
                import yt_dlp
                ydl_base: Dict[str, Any] = {
                    "quiet": True,
                    "no_warnings": True,
                    "noplaylist": True,
                    "js_runtimes": {"node": {}},
                    "remote_components": ["ejs:github"],
                }
                try:
                    with yt_dlp.YoutubeDL({**ydl_base, "format": fmt}) as ydl:
                        info = ydl.extract_info(raw_url, download=False)
                except Exception:
                    with yt_dlp.YoutubeDL(ydl_base) as ydl:
                        info = ydl.extract_info(raw_url, download=False)
                direct = info.get("url")
                if not direct and info.get("requested_formats"):
                    direct = info["requested_formats"][0].get("url")
                if direct:
                    self._resolved_source = direct
                    self._is_loopable_source = not bool(info.get("is_live"))
                    return self._resolved_source
            except Exception as exc:
                print(f"[LiveCameraWorker] yt_dlp resolve warning for {raw_url}: {exc}")

        self._resolved_source = raw_url
        self._is_loopable_source = raw_url.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".webm"))
        return self._resolved_source

    def connect_and_capture_snapshot(self) -> Optional[np.ndarray]:
        """Attempts connection and captures a single sharp snapshot frame."""
        source = self._resolve_source()
        cap = self._open_capture(source)
        if not cap.isOpened():
            return None

        snapshot = None
        # Read a couple frames to let exposure / auto-gain settle
        for _ in range(5):
            loop_t0 = time.perf_counter()
            ret, frame = cap.read()
            if ret and frame is not None:
                snapshot = frame
                break

        cap.release()
        if snapshot is not None:
            self.last_raw_frame = snapshot
            self.is_connected = True
        return snapshot

    @staticmethod
    def _normalize_imgsz(imgsz: int | str) -> int:
        clamped = max(160, min(1280, int(imgsz)))
        return int(round(clamped / 32.0) * 32)

    def _use_model_handle(self, handle: SharedModelHandle) -> None:
        self._model_handle = handle
        self.model = handle.model
        self._loaded_model_name = handle.model_name
        if handle.fixed_imgsz is not None:
            self.live_imgsz = handle.fixed_imgsz

    def start(self):
        """Starts live frame grabber and inference loops."""
        if self.is_running:
            return
        self.is_running = True

        # Initialize shared detector from ModelPool & annotators
        model_name = self.spec.detector.model or "yolo11n.pt"
        handle = ModelPool.acquire(
            model_name,
            classes=list(self.spec.detector.classes or []) if self.spec and self.spec.detector else None,
            imgsz=self.live_imgsz,
        )
        self._use_model_handle(handle)
        
        self.box_annotator = sv.BoxAnnotator(thickness=2)
        self.trace_annotator = sv.TraceAnnotator(trace_length=30, thickness=2)

        self._setup_geometry()

        if os.getenv("VISIONHARNESS_PREVIEW_FLOW", "1") == "1":
            self._preview_flow_thread = threading.Thread(target=self._preview_flow_loop, daemon=True)
            self._preview_flow_thread.start()

        # Start continuous frame grabber thread (unless frames are pushed via HTTP/tab share)
        if self.stream_url != "push":
            save_live_stream_state(
                self.session_id,
                self.stream_url,
                alert_rules=self.list_alert_rules(),
                spec=self.spec.model_dump() if self.spec else None,
            )
            self.grabber_thread = threading.Thread(target=self._frame_grabber_loop, daemon=True)
            self.grabber_thread.start()

        # Start decoupled 30fps display/MJPEG thread & async YOLO inference thread
        self.display_thread = threading.Thread(target=self._display_loop, daemon=True)
        self.display_thread.start()
        self.inference_thread = threading.Thread(target=self._inference_loop, daemon=True)
        self.inference_thread.start()

    def _buffer_preview_frame(self, captured_at: float, frame: np.ndarray) -> None:
        self._frame_buffer.append((captured_at, self._frame_seq, frame))
        cutoff = captured_at - self._display_delay_s - PREVIEW_BUFFER_MARGIN_S
        while len(self._frame_buffer) > MAX_REPLAY_FRAMES and self._frame_buffer[1][0] <= cutoff:
            self._frame_buffer.popleft()

    def push_frame_bytes(self, jpeg_bytes: bytes) -> bool:
        """Accept a JPEG-encoded frame pushed from the browser (e.g. Share Tab)."""
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return False
        with self.lock:
            received_at = time.time()
            self.last_raw_frame = frame
            self._last_raw_frame_ts = received_at
            self._frame_seq += 1
            self._buffer_preview_frame(received_at, frame)
            self._frame_event.set()
            self._display_event.set()
            if self._preview_flow_thread is not None:
                self._preview_flow_event.set()
            self.is_connected = True
            self.last_frame_time = received_at
            self.health_status = "online"
        return True

    def hot_swap_model(self, model_path: str, classes: Optional[list] = None) -> Dict[str, Any]:
        """Load a custom YOLO or YOLO-World model via ModelPool and hot-swap it onto this live stream."""
        clean_classes = [str(c).strip() for c in (classes or []) if str(c).strip()]
        with self._perf_lock:
            handle = ModelPool.acquire(model_path, classes=clean_classes or None, imgsz=self.live_imgsz)
            new_model = handle.model
            native_names = list(new_model.names.values()) if isinstance(new_model.names, dict) else list(new_model.names or [])
            with self.lock:
                self._use_model_handle(handle)
                if self.spec and self.spec.detector:
                    self.spec.detector.model = handle.model_name
                    self.spec.detector.classes = clean_classes if clean_classes else [str(n) for n in native_names[:20]]
                    self.spec.metadata["live_imgsz"] = self.live_imgsz
                dumped_spec = self.spec.model_dump() if self.spec else None
        if dumped_spec and self.stream_url != "push":
            update_live_stream_spec(self.session_id, dumped_spec)
        return {
            "status": "loaded",
            "model": handle.model_name,
            "classes": list(self.spec.detector.classes) if self.spec and self.spec.detector else [],
            "model_class_names": [str(n) for n in native_names[:30]],
        }

    def update_spec(self, new_spec: WorkflowSpec):
        """Updates active tracking geometry and parameters on the fly (hot-swapping model if changed)."""
        target_model = new_spec.detector.model if new_spec and new_spec.detector else ""
        if target_model and self.is_running and target_model != self._loaded_model_name:
            try:
                with self._perf_lock:
                    handle = ModelPool.acquire(
                        target_model,
                        classes=list(new_spec.detector.classes or []) if new_spec and new_spec.detector else None,
                        imgsz=self.live_imgsz,
                    )
                    with self.lock:
                        self._use_model_handle(handle)
            except Exception as exc:
                raise RuntimeError(f"Failed to load detector '{target_model}': {exc}") from exc
        with self.lock:
            old_geom = (
                [z.model_dump() for z in (self.spec.zones or [])] if self.spec else [],
                [l.model_dump() for l in (self.spec.lines or [])] if self.spec else [],
                [iz.model_dump() for iz in (getattr(self.spec, "ignore_zones", None) or [])] if self.spec else [],
            )
            new_geom = (
                [z.model_dump() for z in (new_spec.zones or [])] if new_spec else [],
                [l.model_dump() for l in (new_spec.lines or [])] if new_spec else [],
                [iz.model_dump() for iz in (getattr(new_spec, "ignore_zones", None) or [])] if new_spec else [],
            )
            new_spec.metadata["live_imgsz"] = self.live_imgsz
            self.spec = new_spec
            if new_geom != old_geom:
                self._setup_geometry()
            if (
                self.model is not None
                and "world" in (self._loaded_model_name or "").lower()
                and new_spec
                and new_spec.detector
                and new_spec.detector.classes
            ):
                try:
                    self.model.set_classes(list(new_spec.detector.classes))
                except Exception as exc:
                    print(f"[LiveCameraWorker] YOLO-World set_classes error: {exc}")
            dumped_spec = self.spec.model_dump() if self.spec else None
        if dumped_spec and self.stream_url != "push":
            update_live_stream_spec(self.session_id, dumped_spec)

    def _setup_geometry(self):
        """Builds spatial zones/lines with current frame dimensions."""
        if self.last_raw_frame is None:
            w, h = 1280, 720
        else:
            h, w = self.last_raw_frame.shape[:2]

        self.polygon_zones = []
        self.polygon_zone_names = []
        self.polygon_annotators = []
        self.ignore_zones = []
        self.line_zones = []
        self.line_annotators = []

        # Polygon zones (indexed by name for per-zone rule binding)
        if self.spec.zones:
            for idx_z, z in enumerate(self.spec.zones):
                pts = np.array(
                    [[int(pt.x * w) if pt.x <= 1.0 else int(pt.x),
                      int(pt.y * h) if pt.y <= 1.0 else int(pt.y)] for pt in z.polygon],
                    dtype=np.int32
                )
                pz = sv.PolygonZone(
                    polygon=pts,
                    triggering_anchors=[sv.Position.CENTER],
                )
                pza_clear = sv.PolygonZoneAnnotator(zone=pz, color=sv.Color.from_hex("#10b981"), thickness=2)
                pza_breach = sv.PolygonZoneAnnotator(zone=pz, color=sv.Color.from_hex("#ef4444"), thickness=2)
                self.polygon_zones.append(pz)
                self.polygon_zone_names.append((z.name or f"zone_{idx_z + 1}").strip().lower())
                self.polygon_annotators.append((pza_clear, pza_breach))

        # Ignore / exclusion masks (detections centered inside are suppressed)
        if getattr(self.spec, "ignore_zones", None):
            for iz in self.spec.ignore_zones:
                pts = np.array(
                    [[int(pt.x * w) if pt.x <= 1.0 else int(pt.x),
                      int(pt.y * h) if pt.y <= 1.0 else int(pt.y)] for pt in iz.polygon],
                    dtype=np.int32,
                )
                if len(pts) >= 3:
                    self.ignore_zones.append(
                        sv.PolygonZone(polygon=pts, triggering_anchors=[sv.Position.CENTER])
                    )

        # Line crossing counters
        if self.spec.lines:
            for l in self.spec.lines:
                sx = int(l.start.x * w) if l.start.x <= 1.0 else int(l.start.x)
                sy = int(l.start.y * h) if l.start.y <= 1.0 else int(l.start.y)
                ex = int(l.end.x * w) if l.end.x <= 1.0 else int(l.end.x)
                ey = int(l.end.y * h) if l.end.y <= 1.0 else int(l.end.y)
                lz = sv.LineZone(
                    start=sv.Point(sx, sy),
                    end=sv.Point(ex, ey),
                    triggering_anchors=[sv.Position.CENTER],
                )
                lza = sv.LineZoneAnnotator(thickness=2, text_scale=0.5)
                self.line_zones.append(lz)
                self.line_annotators.append(lza)

    def _prefer_rtsp_substream(self, url: str) -> str:
        """Optionally rewrite Hikvision/Dahua main-stream RTSP URLs to sub-stream for lighter CPU decode."""
        if not isinstance(url, str) or not url.lower().startswith("rtsp://"):
            return url
        if os.getenv("VISIONHARNESS_RTSP_SUBSTREAM", "0").lower() not in ("1", "true", "yes"):
            return url
        import re as _re
        # Hikvision: /Streaming/Channels/101 -> /Streaming/Channels/102
        rewritten = _re.sub(r"(/Streaming/Channels/\d+)01\b", r"\g<1>02", url, flags=_re.IGNORECASE)
        # Dahua: subtype=0 -> subtype=1
        rewritten = _re.sub(r"(\bsubtype=)0\b", r"\g<1>1", rewritten, flags=_re.IGNORECASE)
        return rewritten

    def _open_capture(self, source):
        """Open VideoCapture with TCP RTSP transport and bounded timeouts."""
        if isinstance(source, str) and (source.startswith("rtsp://") or source.startswith("http://") or source.startswith("https://")):
            source = self._prefer_rtsp_substream(source)
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;5000000"
            cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000)
        else:
            cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _frame_grabber_loop(self):
        """Continuous grabber loop with auto-reconnect and default looping for VOD/YouTube."""
        source = self._resolve_source()
        original_source = source
        preview_source = [source]
        if isinstance(source, str) and os.path.isfile(source):
            from visionharness.runtime.video_preview_cache import prepare_video_preview, preview_cache_path

            max_width = int(os.getenv("VISIONHARNESS_MAX_FRAME_WIDTH", "1280"))
            if max_width > 0:
                try:
                    cached = preview_cache_path(source, max_width)
                    if cached.is_file():
                        source = preview_source[0] = str(cached)
                except OSError:
                    pass

            def prepare_preview():
                preview_source[0] = prepare_video_preview(
                    original_source, max_width, lambda: self.is_running
                )

            threading.Thread(target=prepare_preview, daemon=True).start()
        cap = self._open_capture(source)
        if not cap.isOpened() and source != original_source:
            cap.release()
            source = preview_source[0] = original_source
            cap = self._open_capture(source)
        consecutive_failures = 0

        while self.is_running:
            if not cap.isOpened():
                self.is_connected = False
                time.sleep(1.5)
                cap.release()
                cap = self._open_capture(source)
                consecutive_failures = 0
                continue

            loop_t0 = time.perf_counter()
            ret, frame = cap.read()
            if not ret or frame is None:
                # Loop local video files and non-live YouTube/VOD streams back to start
                if self._is_loopable_source:
                    if preview_source[0] != source:
                        candidate = self._open_capture(preview_source[0])
                        if candidate.isOpened():
                            cap.release()
                            cap = candidate
                            source = preview_source[0]
                            continue
                        candidate.release()
                    seek_ok = cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    if not seek_ok:
                        cap.release()
                        cap = self._open_capture(source)
                    time.sleep(0.03)
                    continue
                consecutive_failures += 1
                if consecutive_failures >= 10:
                    # Stream dropped/stalled — release and reconnect cleanly
                    self.is_connected = False
                    self.health_status = "reconnecting"
                    if (time.time() - self.last_frame_time) > 15.0 and not self._offline_notified:
                        self.health_status = "offline"
                        self._offline_notified = True
                        dispatch_health_notification(
                            self.session_id,
                            self.spec.name or self.stream_url,
                            "offline",
                            f"No frames received for >15s from {self.stream_url}",
                        )
                    cap.release()
                    time.sleep(1.5)
                    cap = self._open_capture(source)
                    consecutive_failures = 0
                else:
                    time.sleep(0.1)
                continue

            consecutive_failures = 0
            recovered = self._offline_notified
            max_w = int(os.getenv("VISIONHARNESS_MAX_FRAME_WIDTH", "1280"))
            if max_w > 0 and frame.shape[1] > max_w:
                scale = max_w / float(frame.shape[1])
                frame = cv2.resize(frame, (max_w, max(1, int(frame.shape[0] * scale))), interpolation=cv2.INTER_LINEAR)
            with self.lock:
                now_cap = time.time()
                self.last_raw_frame = frame
                self._last_raw_frame_ts = now_cap
                self._frame_seq += 1
                self._buffer_preview_frame(now_cap, frame)
                self._frame_event.set()
                self._display_event.set()
                if self._preview_flow_thread is not None:
                    self._preview_flow_event.set()
                self.is_connected = True
                self.last_frame_time = now_cap
                self.health_status = "online"
                self._offline_notified = False
            if recovered:
                dispatch_health_notification(
                    self.session_id,
                    self.spec.name or self.stream_url,
                    "online",
                    "Camera stream reconnected.",
                )

            if self._nvr_enabled():
                if self._nvr_recorder is None:
                    from visionharness.runtime.nvr_recorder import RollingNVRRecorder
                    self._nvr_recorder = RollingNVRRecorder(self.session_id)
                self._nvr_recorder.write_frame(frame)
            elif self._nvr_recorder is not None:
                self._nvr_recorder.close()
                self._nvr_recorder = None

            if self._is_loopable_source:
                src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
                if src_fps <= 1.0 or src_fps > 60.0:
                    src_fps = 25.0
                remaining = (1.0 / src_fps) - (time.perf_counter() - loop_t0)
                if remaining > 0.001:
                    time.sleep(remaining)

        cap.release()

    def _nvr_enabled(self) -> bool:
        meta = getattr(self.spec, "metadata", None) or {}
        if "nvr_enabled" in meta:
            return bool(meta.get("nvr_enabled"))
        return os.getenv("VISIONHARNESS_NVR_ENABLED", "0").lower() in ("1", "true", "yes")

    def set_nvr_enabled(self, enabled: bool) -> bool:
        with self.lock:
            if not self.spec.metadata:
                self.spec.metadata = {}
            self.spec.metadata["nvr_enabled"] = bool(enabled)
            if not enabled and self._nvr_recorder is not None:
                self._nvr_recorder.close()
                self._nvr_recorder = None
            dumped = self.spec.model_dump()
        if self.stream_url != "push":
            update_live_stream_spec(self.session_id, dumped)
        return bool(enabled)

    def set_perf_config(
        self,
        detect_stride: Optional[int] = None,
        imgsz: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Dynamically adjust detection stride (1-8) and inference resolution (imgsz)."""
        with self._perf_lock:
            new_size = self._normalize_imgsz(imgsz) if imgsz is not None else self.live_imgsz
            with self.lock:
                handle = self._model_handle
                classes = list(self.spec.detector.classes or [])
            replacement = None
            if handle is not None and handle.fixed_imgsz is not None and new_size != handle.fixed_imgsz:
                if not handle.model_name.lower().endswith(".pt"):
                    raise ValueError(f"This export has a fixed {handle.fixed_imgsz}px input. Load its .pt weights to change size.")
                replacement = ModelPool.acquire(handle.model_name, classes=classes, imgsz=new_size)
                if replacement.fixed_imgsz not in (None, new_size):
                    raise ValueError(f"The detector did not provide a {new_size}px model.")
                with replacement.infer_lock:
                    if not replacement.is_ready:
                        warmup = {"imgsz": new_size, "verbose": False}
                        if replacement.infer_device:
                            warmup["device"] = replacement.infer_device
                        try:
                            replacement.model.predict(np.zeros((new_size, new_size, 3), dtype=np.uint8), **warmup)
                        except Exception as exc:
                            raise ValueError(f"Couldn’t prepare the {new_size}px detector on {replacement.runtime_backend}.") from exc
                        replacement.is_ready = True
            with self.lock:
                if replacement is not None:
                    self._use_model_handle(replacement)
                if detect_stride is not None:
                    self.detect_stride = max(1, min(8, int(detect_stride)))
                    self.spec.metadata["detect_stride"] = self.detect_stride
                if imgsz is not None:
                    self.live_imgsz = new_size
                    self.spec.metadata["live_imgsz"] = new_size
                dumped = self.spec.model_dump()
                response = {
                    "detect_stride": self.detect_stride,
                    "live_imgsz": self.live_imgsz,
                    "runtime_backend": self._model_handle.runtime_backend if self._model_handle else "pytorch",
                }
            if self.stream_url != "push":
                update_live_stream_spec(self.session_id, dumped)
            return response

    def set_dashboard_cards(self, cards: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Pin custom dashboard widget cards below the live stream canvas."""
        cleaned = [dict(c) for c in (cards or []) if isinstance(c, dict)]
        with self.lock:
            self.dashboard_cards = cleaned
        return cleaned

    def _motion_gate_enabled(self) -> bool:
        meta = getattr(self.spec, "metadata", None) or {}
        if "motion_gate" in meta:
            return bool(meta.get("motion_gate"))
        return os.getenv("VISIONHARNESS_MOTION_GATE", "0").lower() in ("1", "true", "yes")

    def _has_motion(self, frame: np.ndarray) -> bool:
        """Lightweight 160x90 grayscale frame-diff check to skip YOLO on static idle scenes."""
        small = cv2.resize(frame, (160, 90))
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if self._prev_motion_gray is None:
            self._prev_motion_gray = gray
            self._last_motion_ts = time.time()
            return True
        diff = cv2.absdiff(self._prev_motion_gray, gray)
        self._prev_motion_gray = gray
        changed_ratio = float(np.mean(diff > 18))
        now = time.time()
        if changed_ratio >= 0.004:
            self._last_motion_ts = now
            return True
        return (now - self._last_motion_ts) <= 3.0

    def _render_overlays(
        self,
        raw: np.ndarray,
        detections: Optional[sv.Detections],
        labels: List[str],
        cur_inside_count: int,
        preview_timings: Optional[Dict[str, float]] = None,
        preview_mode: Optional[PreviewOverlayMode] = None,
    ) -> np.ndarray:
        """Draw bounding boxes, labels, trails, polygons, and tripwire lines onto a frame."""
        annotated = raw.copy()
        out_cfg = getattr(self.spec, "output", None)
        draw_trails = getattr(out_cfg, "draw_trails", True)
        draw_boxes = getattr(out_cfg, "draw_bounding_boxes", True)
        draw_ids = getattr(out_cfg, "draw_tracking_ids", True)
        if preview_mode is not None:
            draw_boxes = preview_mode != "off"
            draw_trails = draw_ids = preview_mode == "full"

        lock_started = time.perf_counter() if preview_timings is not None else 0.0
        with self._render_lock:
            if preview_timings is not None:
                draw_started = time.perf_counter()
                preview_timings["render_lock_wait"] = (draw_started - lock_started) * 1000
            if detections is not None and len(detections) > 0:
                if draw_trails and self.trace_annotator and detections.tracker_id is not None:
                    try:
                        annotated = self.trace_annotator.annotate(scene=annotated, detections=detections)
                    except Exception:
                        pass
                if draw_boxes and self.box_annotator:
                    annotated = self.box_annotator.annotate(scene=annotated, detections=detections)
                if draw_ids and labels and len(labels) == len(detections):
                    _draw_detection_labels(annotated, detections, labels)

            for pz, (pza_clear, pza_breach) in zip(self.polygon_zones, self.polygon_annotators):
                pza = pza_breach if cur_inside_count > 0 else pza_clear
                annotated = pza.annotate(scene=annotated)
            for lz, lza in zip(self.line_zones, self.line_annotators):
                annotated = lza.annotate(frame=annotated, line_counter=lz)
        if preview_timings is not None:
            preview_timings["overlay_draw"] = (time.perf_counter() - draw_started) * 1000
        return annotated

    def set_preview_sync(self, enabled: bool) -> None:
        with self.lock:
            self.preview_sync = enabled
            self._display_event.set()
            self._preview_flow_event.set()

    def _preview_flow_loop(self) -> None:
        flow = PreviewOpticalFlow()
        while self.is_running:
            self._preview_flow_event.wait()
            self._preview_flow_event.clear()
            while self.is_running:
                with self.lock:
                    anchor_seq = self._last_inferred_seq
                    target_seq = self._frame_seq
                    raw = self._last_inferred_frame
                    detections = self._last_detections
                    output = self.spec.output
                    overlays_hidden = self.preview_overlay_mode == "off" or (
                        self.preview_overlay_mode is None
                        and not (output.draw_bounding_boxes or output.draw_tracking_ids or output.draw_trails)
                    )
                    if (
                        self.preview_sync or overlays_hidden or raw is None
                        or detections is None or detections.tracker_id is None or not len(detections)
                        or not 0 < target_seq - anchor_seq <= MAX_REPLAY_FRAMES
                    ):
                        break
                    frames = [(seq, frame) for _, seq, frame in self._frame_buffer if seq > anchor_seq]

                started = time.perf_counter()
                tracked_frames: Dict[int, Dict[int, np.ndarray]] = {}
                flow.advance(
                    anchor_seq, raw, detections.tracker_id, detections.xyxy, frames, target_seq,
                    on_frame=tracked_frames.__setitem__,
                )
                elapsed_ms = (time.perf_counter() - started) * 1000
                with self.lock:
                    if anchor_seq == self._last_inferred_seq:
                        self._preview_flow_boxes.update(tracked_frames)
                        previous_ms = self._preview_timing_ms.get("optical_flow", elapsed_ms)
                        self._preview_timing_ms["optical_flow"] = previous_ms * 0.85 + elapsed_ms * 0.15
                if not flow.has_pending_frames(target_seq):
                    break
                time.sleep(0.001)

    def _display_loop(self):
        """Produce smooth or detection-synced MJPEG preview frames."""
        previous_sync = False

        while self.is_running:
            raw = None
            cached_det = None
            cached_labels: List[str] = []
            cur_inside = 0
            det_ts = 0.0
            now_disp = time.time()
            target_ts = now_disp - self._display_delay_s
            frame_ts = 0.0
            det_hist: list = []
            flow_boxes = None
            flow_ts = 0.0
            frame_lock_started = time.perf_counter()
            with self.lock:
                frame_lock_wait_ms = (time.perf_counter() - frame_lock_started) * 1000
                preview_tracks = self._preview_tracks
                sync = self.preview_sync
                if sync != previous_sync:
                    self._last_displayed_seq = -1
                    self._preview_frame_times.clear()
                    previous_sync = sync
                chosen = None
                if sync:
                    if self._last_inferred_frame is not None and self._last_inferred_seq != self._last_displayed_seq:
                        raw = self._last_inferred_frame
                        self._last_displayed_seq = self._last_inferred_seq
                        cached_det = self._last_detections
                        cached_labels = self._last_labels
                        cur_inside = self.current_inside
                elif self._display_delay_s > 0.0 and self._frame_buffer:
                    # Pick the newest buffered frame captured at or before target_ts
                    for ts_f, seq_f, frm_f in self._frame_buffer:
                        if ts_f <= target_ts:
                            chosen = (ts_f, seq_f, frm_f)
                        else:
                            break
                    if chosen is None:
                        # Buffer still warming up: show oldest available frame
                        chosen = self._frame_buffer[0]
                    if chosen is not None and chosen[1] != self._last_displayed_seq:
                        frame_ts, seq_f, frm_f = chosen
                        raw = frm_f
                        self._last_displayed_seq = seq_f
                        det_hist = list(self._det_history)
                        cached_det = self._last_detections
                        cached_labels = list(self._last_labels)
                        cur_inside = self.current_inside
                        det_ts = self._last_det_ts
                elif self.last_raw_frame is not None and self._frame_seq != self._last_displayed_seq:
                    raw = self.last_raw_frame
                    frame_ts = self._last_raw_frame_ts
                    self._last_displayed_seq = self._frame_seq
                    cached_det = self._last_detections
                    cached_labels = list(self._last_labels)
                    cur_inside = self.current_inside
                    det_ts = self._last_det_ts

                if not sync and raw is not None and self.preview_overlay_mode != "off":
                    flow_boxes = self._preview_flow_boxes.get(self._last_displayed_seq)
                    flow_ts = self._last_det_ts

            selection_finished = time.perf_counter()
            preview_timings = {"frame_lock_wait": frame_lock_wait_ms}
            if raw is not None:
                interpolated = False
                if det_hist and frame_ts > 0.0:
                    prev_entry = None
                    next_entry = None
                    for entry in det_hist:
                        if entry[0] <= frame_ts:
                            prev_entry = entry
                        else:
                            next_entry = entry
                            break
                    if prev_entry is not None and next_entry is not None:
                        t0, d0, l0, ins0 = prev_entry
                        t1, d1, _, _ = next_entry
                        cached_det = d0
                        cached_labels = list(l0)
                        cur_inside = ins0
                        det_ts = t0
                        span = t1 - t0
                        if span > 0.001 and d0 is not None and len(d0) > 0:
                            alpha = min(1.0, max(0.0, (frame_ts - t0) / span))
                            next_map = {}
                            if d1 is not None and len(d1) > 0 and d1.tracker_id is not None:
                                for j, tid_n in enumerate(d1.tracker_id):
                                    next_map[int(tid_n)] = d1.xyxy[j]
                            if d0.tracker_id is not None and next_map:
                                interp_xyxy = d0.xyxy.copy()
                                for i, tid_p in enumerate(d0.tracker_id):
                                    nxt = next_map.get(int(tid_p))
                                    if nxt is not None:
                                        interp_xyxy[i] = (1.0 - alpha) * d0.xyxy[i] + alpha * nxt
                                cached_det = sv.Detections(
                                    xyxy=interp_xyxy,
                                    confidence=d0.confidence,
                                    class_id=d0.class_id,
                                    tracker_id=d0.tracker_id,
                                )
                            interpolated = True
                    elif prev_entry is not None:
                        t0, d0, l0, ins0 = prev_entry
                        cached_det = d0
                        cached_labels = list(l0)
                        cur_inside = ins0
                        det_ts = t0
                    elif next_entry is not None:
                        cached_det = None
                        cached_labels = []

                if not sync and not interpolated and cached_det is not None and det_ts > 0.0:
                    cached_det = _predict_preview_detections(
                        cached_det, preview_tracks, det_ts, frame_ts, flow_boxes if flow_ts == det_ts else None
                    )
                preview_timings["overlay_prepare"] = (time.perf_counter() - selection_finished) * 1000
                annotated = self._render_overlays(
                    raw, cached_det, cached_labels, cur_inside, preview_timings, self.preview_overlay_mode
                )
            else:
                self._display_event.wait(timeout=0.05)
                self._display_event.clear()
                continue
            now = time.time()
            encode_started = time.perf_counter()
            encoded, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 68])
            if not encoded:
                continue
            jpeg_bytes = jpeg.tobytes()
            preview_timings["jpeg_encode"] = (time.perf_counter() - encode_started) * 1000
            with self.lock:
                if sync != self.preview_sync:
                    continue
                for stage, elapsed_ms in preview_timings.items():
                    previous_ms = self._preview_timing_ms.get(stage, elapsed_ms)
                    self._preview_timing_ms[stage] = previous_ms * 0.85 + elapsed_ms * 0.15
                self.last_annotated_frame = annotated
                self.last_jpeg_bytes = jpeg_bytes
                self.total_frames += 1
                completed_at = time.monotonic()
                self._preview_frame_times.append(completed_at)
                cutoff = completed_at - PREVIEW_FPS_WINDOW_S
                while self._preview_frame_times[0] <= cutoff:
                    self._preview_frame_times.popleft()
                if (now - self._last_ring_sample_time) >= 0.18:
                    self._clip_ring.append((now, jpeg_bytes))
                    self._last_ring_sample_time = now

    def _track_frame(self, model, model_name: str, raw: np.ndarray, **kwargs):
        trackers = self._live_trackers if self._tracker_model_name == model_name else []

        def restore_trackers(predictor):
            if trackers:
                predictor.trackers = trackers
            elif hasattr(predictor, "trackers"):
                del predictor.trackers

        callbacks = model.callbacks["on_predict_start"]
        callbacks.insert(0, restore_trackers)
        try:
            result = model.track(raw, **kwargs)[0]
            self._live_trackers = model.predictor.trackers
            self._tracker_model_name = model_name
            return result
        finally:
            callbacks.remove(restore_trackers)

    def _inference_loop(self):
        """Runs YOLO detection + ByteTrack asynchronously on the latest available frame."""
        last_infer_t = time.time()
        fps_smoothing = 0.9

        while self.is_running:
            raw = None
            raw_ts = 0.0
            raw_seq = -1
            with self.lock:
                if self.last_raw_frame is not None and self._frame_seq != self._last_processed_seq:
                    raw = self.last_raw_frame.copy()
                    raw_ts = self._last_raw_frame_ts
                    raw_seq = self._frame_seq
                    self._last_processed_seq = raw_seq

            if raw is None:
                self._frame_event.wait(timeout=0.05)
                self._frame_event.clear()
                continue

            if self._motion_gate_enabled() and not self._has_motion(raw):
                self.motion_skipped_frames += 1
                time.sleep(0.05)
                continue

            self._stride_counter += 1
            stride = max(1, int(self.detect_stride))
            if stride > 1 and self._last_detections is not None and (self._stride_counter % stride) != 1:
                continue

            with self.lock:
                handle = self._model_handle
                model = self.model
                model_name = self._loaded_model_name
                imgsz = self.live_imgsz
                detector_classes = tuple(self.spec.detector.classes or [])
                detector_confidence = self.spec.detector.confidence
            model_names = model.names if model else {}

            # Class mapping
            class_ids = None
            if detector_classes and model:
                name_to_id = {name.lower(): class_id for class_id, name in model_names.items()}
                c_ids = [name_to_id[name.lower()] for name in detector_classes if name.lower() in name_to_id]
                if c_ids:
                    class_ids = c_ids

            # YOLO inference + CCTV-tuned ByteTrack (protected by shared model lock for multi-camera safety)
            tracker_cfg = os.path.join(os.path.dirname(__file__), "bytetrack_cctv.yaml")
            if not os.path.exists(tracker_cfg):
                tracker_cfg = "bytetrack.yaml"
            infer_lock = handle.infer_lock if handle else None
            infer_device = handle.infer_device if handle else None
            track_kwargs: Dict[str, Any] = {
                "persist": True,
                "tracker": tracker_cfg,
                "imgsz": imgsz,
                "conf": detector_confidence,
                "classes": class_ids,
                "verbose": False,
            }
            if infer_device:
                track_kwargs["device"] = infer_device
            if infer_lock:
                with infer_lock:
                    results = self._track_frame(model, model_name, raw, **track_kwargs)
                    handle.is_ready = True
            else:
                results = self._track_frame(model, model_name, raw, **track_kwargs)

            detections = sv.Detections.from_ultralytics(results)

            # Suppress detections inside ignore/exclusion masks
            if self.ignore_zones and len(detections) > 0:
                keep = np.ones(len(detections), dtype=bool)
                for iz in self.ignore_zones:
                    masked = iz.trigger(detections=detections)
                    if masked is not None:
                        keep &= ~np.asarray(masked, dtype=bool)
                detections = detections[keep]

            active_tids = []
            primary_cls = detector_classes[0] if detector_classes else "object"
            if detections.tracker_id is not None:
                for idx_t, tid in enumerate(detections.tracker_id):
                    tid_int = int(tid)
                    active_tids.append(tid_int)
                    if tid_int not in self.unique_track_ids:
                        self.unique_track_ids.add(tid_int)
                        cls_name = primary_cls
                        if detections.class_id is not None and idx_t < len(detections.class_id):
                            cls_name = str(model_names.get(int(detections.class_id[idx_t]), primary_cls)).lower()
                        log_event(self.session_id, "new_track", object_class=cls_name, count=1, meta={"track_id": tid_int})

            # Spatial trigger checks (per-zone masks + overall occupancy)
            prev_entered = self.total_entered
            cur_inside_count = 0
            in_any_zone = np.zeros(len(detections), dtype=bool) if len(detections) > 0 else np.zeros(0, dtype=bool)
            zone_masks: Dict[str, np.ndarray] = {}
            if self.polygon_zones:
                for zname, pz in zip(self.polygon_zone_names, self.polygon_zones):
                    is_in = pz.trigger(detections=detections)
                    if is_in is not None:
                        mask = np.asarray(is_in, dtype=bool)
                        zone_masks[zname] = mask
                        in_any_zone |= mask
                        cur_inside_count += int(np.sum(mask))
                        if detections.tracker_id is not None:
                            for inside, tid_val in zip(mask, detections.tracker_id):
                                if inside:
                                    tid = int(tid_val)
                                    cur_f = self.zone_visitor_frames.get(tid, 0) + 1
                                    self.zone_visitor_frames[tid] = cur_f
                                    if cur_f >= 5:
                                        self.total_entered = len([k for k, v in self.zone_visitor_frames.items() if v >= 5])
                        elif cur_inside_count > self.total_entered:
                            self.total_entered = cur_inside_count
            if self.total_entered > prev_entered:
                log_event(self.session_id, "zone_enter", object_class=primary_cls, count=self.total_entered - prev_entered)

            if cur_inside_count > self.peak_occupancy:
                self.peak_occupancy = cur_inside_count
            self.current_inside = cur_inside_count
            self.active_tracks = len(active_tids) if active_tids else len(detections)

            now_dwell = time.time()
            if cur_inside_count > 0:
                if self._zone_occupied_since is None:
                    self._zone_occupied_since = now_dwell
                self._zone_empty_since = None
                self.zone_dwell_sec = round(now_dwell - self._zone_occupied_since, 1)
                self.zone_absent_sec = 0.0
            else:
                if self._zone_empty_since is None:
                    self._zone_empty_since = now_dwell
                self._zone_occupied_since = None
                self.zone_dwell_sec = 0.0
                self.zone_absent_sec = round(now_dwell - self._zone_empty_since, 1)

            # WhatsApp Alert Trigger Hook (Throttle: at most 1 alert every 45 seconds)
            if cur_inside_count > 0 and (time.time() - self.last_wa_alert_time) > 45:
                self.last_wa_alert_time = time.time()
                self._dispatch_whatsapp_alert(cur_inside_count, raw)

            prev_in = self.in_count
            prev_out = self.out_count
            total_in = 0
            total_out = 0
            crossed_in = np.zeros(len(detections), dtype=bool)
            crossed_out = np.zeros(len(detections), dtype=bool)
            for lz in self.line_zones:
                line_in, line_out = lz.trigger(detections=detections)
                crossed_in |= line_in
                crossed_out |= line_out
                total_in += int(getattr(lz, "in_count", 0))
                total_out += int(getattr(lz, "out_count", 0))
            delta_in = max(0, total_in - prev_in)
            delta_out = max(0, total_out - prev_out)
            if delta_in > 0:
                log_event(self.session_id, "line_in", object_class=primary_cls, count=delta_in)
            if delta_out > 0:
                log_event(self.session_id, "line_out", object_class=primary_cls, count=delta_out)
            self.in_count = total_in
            self.out_count = total_out

            # Build labels & publish cached detections for the decoupled 30fps display loop
            labels = []
            if len(detections) > 0:
                for idx_l in range(len(detections)):
                    cls_name = primary_cls
                    if detections.class_id is not None and idx_l < len(detections.class_id):
                        cls_name = str(model_names.get(int(detections.class_id[idx_l]), primary_cls))
                    if detections.tracker_id is not None and idx_l < len(detections.tracker_id):
                        tid_l = int(detections.tracker_id[idx_l])
                        ref_lbl = self._matched_ref_names.get(tid_l)
                        if ref_lbl:
                            labels.append(f"MATCH: {ref_lbl} #{tid_l}")
                        else:
                            labels.append(f"{cls_name} #{tid_l}")
                    else:
                        labels.append(cls_name)

            captured_at = raw_ts if raw_ts > 0.0 else time.time()
            preview_tracks = _update_preview_motion(self._preview_tracks, detections, captured_at)

            with self.lock:
                self._last_inferred_frame = raw
                self._last_inferred_seq = raw_seq
                self._preview_flow_boxes.clear()
                if self._preview_flow_thread is not None:
                    self._preview_flow_event.set()
                self._last_detections = detections
                self._last_labels = labels
                self._last_det_ts = captured_at
                self._preview_tracks = preview_tracks
                self._det_history.append((self._last_det_ts, detections, list(labels), self.current_inside))
                if self.preview_sync:
                    self._display_event.set()

            # Multi-rule real-time evaluation (per-zone binding, per-track dwell time, VLM verify, MP4 clip)
            with self.lock:
                rules_snapshot = list(self.alert_rules)
            alert_frame = None
            render_event_frame = partial(self._render_overlays, raw, detections, labels, cur_inside_count)

            def get_alert_frame() -> np.ndarray:
                nonlocal alert_frame
                if alert_frame is None:
                    alert_frame = render_event_frame()
                return alert_frame

            now_ts = time.time()
            for rule in rules_snapshot:
                if not rule or not rule.get("classes"):
                    continue
                rid = rule.get("rule_id", "default")
                st = self._rule_states.setdefault(rid, self._new_rule_state())

                if not is_within_active_hours(rule.get("active_hours")):
                    st["consecutive_hits"] = 0
                    st["first_seen_time"] = None
                    st["track_first_seen"].clear()
                    st["track_last_seen"].clear()
                    st.get("observations", {}).clear()
                    continue

                lt = rule.get("line_trigger")
                if lt:
                    if not self.line_zones:
                        continue
                    if rule.get("pipeline"):
                        crossed_tracks = (crossed_in if lt == "in" else crossed_out if lt == "out"
                                          else crossed_in | crossed_out)
                        if detections.tracker_id is None or detections.class_id is None:
                            continue
                        for index in np.flatnonzero(crossed_tracks):
                            track_id = int(detections.tracker_id[index])
                            class_name = str(model_names.get(int(detections.class_id[index]), primary_cls)).lower()
                            if track_id < 0 or class_name not in rule["classes"]:
                                continue
                            if detections.confidence is not None and detections.confidence[index] < rule["min_confidence"]:
                                continue
                            self._queue_track_pipeline(
                                rule, st, [class_name], now_ts, render_event_frame, [track_id],
                                raw, detections.xyxy[index].tolist(),
                            )
                        continue
                    crossed = (
                        (lt in ("in", "both") and delta_in > 0)
                        or (lt in ("out", "both") and delta_out > 0)
                    )
                    if crossed and (now_ts - st["last_alert_time"]) >= rule.get("cooldown_sec", 15.0):
                        crossing_count = (delta_in if lt == "in" else delta_out if lt == "out" else (delta_in + delta_out))
                        self._trigger_rule_alert(rule, st, rule["classes"], max(1, crossing_count), now_ts, get_alert_frame(), track_ids=[])
                    continue

                if not model:
                    continue

                target_set = set(rule["classes"])
                min_conf = float(rule.get("min_confidence", 0.55))
                min_frames = int(rule.get("min_consecutive_frames", 3))
                min_cnt = max(1, int(rule.get("min_count", 1)))
                absence_mode = bool(rule.get("alert_on_absence", False))
                req_zone = (rule.get("zone_name") or "").strip().lower()
                if (req_zone and req_zone not in zone_masks) or (rule.get("zone_only") and not self.polygon_zones):
                    continue
                if req_zone and req_zone in zone_masks:
                    active_zone_mask = zone_masks[req_zone]
                    use_zone_mask = True
                elif bool(rule.get("zone_only")) and bool(self.polygon_zones):
                    active_zone_mask = in_any_zone
                    use_zone_mask = True
                else:
                    active_zone_mask = None
                    use_zone_mask = False

                matched: List[str] = []
                matched_tids: List[int] = []
                matched_boxes: List[Any] = []
                matched_tracks = {}
                unique_only = bool(rule.get("unique_tracks_only", False))
                req_ov = rule.get("require_overlap_class")
                miss_ov = rule.get("missing_overlap_class")
                horiz_only = bool(rule.get("horizontal_only", False))
                ref_id = rule.get("reference_id")
                ref_thr = rule.get("reference_threshold")
                ref_meta_emb = None
                if ref_id:
                    from visionharness.runtime.reference_matcher import load_reference_embedding, match_crop
                    ref_meta_emb = load_reference_embedding(ref_id)
                ref_cache = st.setdefault("ref_cache", {})
                if detections.class_id is not None and len(detections.class_id) > 0:
                    confs = detections.confidence if detections.confidence is not None else [1.0] * len(detections.class_id)
                    tids = detections.tracker_id
                    xyxys = detections.xyxy

                    def _boxes_overlap(b1, b2) -> bool:
                        ix1 = max(float(b1[0]), float(b2[0]))
                        iy1 = max(float(b1[1]), float(b2[1]))
                        ix2 = min(float(b1[2]), float(b2[2]))
                        iy2 = min(float(b1[3]), float(b2[3]))
                        return ix2 > ix1 and iy2 > iy1

                    ov_boxes = []
                    ov_target = req_ov or miss_ov
                    if ov_target:
                        for j_d, cid_j in enumerate(detections.class_id):
                            if str(model_names.get(int(cid_j), "")).lower() == ov_target:
                                ov_boxes.append(xyxys[j_d])

                    for idx_d, (cid, conf) in enumerate(zip(detections.class_id, confs)):
                        if use_zone_mask and active_zone_mask is not None:
                            if idx_d >= len(active_zone_mask) or not active_zone_mask[idx_d]:
                                continue
                        cname = str(model_names.get(int(cid), "")).lower()
                        if cname in target_set and float(conf) >= min_conf:
                            if req_ov and not any(_boxes_overlap(xyxys[idx_d], ob) for ob in ov_boxes):
                                continue
                            if miss_ov and any(_boxes_overlap(xyxys[idx_d], ob) for ob in ov_boxes):
                                continue
                            if horiz_only:
                                bx1, by1, bx2, by2 = [float(v) for v in xyxys[idx_d][:4]]
                                bw = max(1.0, bx2 - bx1)
                                bh = max(1.0, by2 - by1)
                                if (bw / bh) < 1.15:
                                    continue
                            tid_int = int(tids[idx_d]) if tids is not None and idx_d < len(tids) else None
                            if ref_id and ref_meta_emb and ref_meta_emb[0] is not None and ref_meta_emb[1] is not None:
                                cached_match = ref_cache.get(tid_int) if tid_int is not None else None
                                if cached_match is None or (not cached_match[0] and cached_match[1] < 3):
                                    is_ref_hit, _score = match_crop(
                                        raw, xyxys[idx_d], ref_meta_emb[0], ref_meta_emb[1], threshold=ref_thr
                                    )
                                    attempts = (cached_match[1] + 1) if cached_match is not None else 1
                                    if tid_int is not None:
                                        ref_cache[tid_int] = (is_ref_hit, attempts)
                                else:
                                    is_ref_hit = cached_match[0]
                                if not is_ref_hit:
                                    continue
                                if tid_int is not None:
                                    self._matched_ref_names[tid_int] = str(ref_meta_emb[0].get("name") or "Target")
                            if unique_only and tid_int is not None and tid_int in st["track_alerted"]:
                                continue
                            matched.append(cname)
                            matched_boxes.append(xyxys[idx_d])
                            if tid_int is not None:
                                matched_tids.append(tid_int)
                                matched_tracks[tid_int] = (cname, xyxys[idx_d])

                min_dur = float(rule.get("min_duration_sec", 0.0))

                if rule.get("per_track") and rule.get("pipeline"):
                    observations = st.setdefault("observations", {})
                    for tid in list(observations):
                        if tid not in matched_tracks:
                            observations.pop(tid)
                    for tid, (name, box) in matched_tracks.items():
                        started, frames = observations.get(tid, (now_ts, 0))
                        observations[tid] = (started, frames + 1)
                        if frames + 1 >= min_frames and now_ts - started >= min_dur:
                            self._queue_track_pipeline(
                                rule, st, [name], now_ts, render_event_frame, [tid], raw, box.tolist(),
                            )
                    continue

                # Per-track dwell time evaluation when tracking individual objects (min_duration_sec > 0, min_count == 1, non-absence)
                if min_dur > 0.0 and not absence_mode and min_cnt == 1 and matched_tids:
                    for tid in matched_tids:
                        if tid not in st["track_first_seen"]:
                            st["track_first_seen"][tid] = now_ts
                        st["track_last_seen"][tid] = now_ts
                    stale = [tid for tid, last_s in st["track_last_seen"].items() if (now_ts - last_s) > 2.0]
                    for tid in stale:
                        st["track_first_seen"].pop(tid, None)
                        st["track_last_seen"].pop(tid, None)
                        st["track_alerted"].discard(tid)

                    qualifying_tids = [
                        tid for tid in matched_tids
                        if (now_ts - st["track_first_seen"].get(tid, now_ts)) >= min_dur
                    ]
                    if qualifying_tids and (now_ts - st["last_alert_time"]) >= rule.get("cooldown_sec", 15.0):
                        if unique_only:
                            st["track_alerted"].update(qualifying_tids)
                            if len(st["track_alerted"]) > 5000:
                                st["track_alerted"].clear()
                        self._trigger_rule_alert(
                            rule,
                            st,
                            sorted(set(matched)),
                            len(qualifying_tids),
                            now_ts,
                            get_alert_frame(),
                            track_ids=qualifying_tids,
                            raw_frame=raw,
                        )
                    continue

                # Scene-level / crowd-threshold / absence evaluation
                condition_met = (len(matched) < min_cnt) if absence_mode else (len(matched) >= min_cnt)
                if condition_met:
                    st["consecutive_hits"] += 1
                    if st["first_seen_time"] is None:
                        st["first_seen_time"] = now_ts
                else:
                    st["consecutive_hits"] = 0
                    st["first_seen_time"] = None

                held_sec = (now_ts - st["first_seen_time"]) if st["first_seen_time"] is not None else 0.0

                if (
                    condition_met
                    and st["consecutive_hits"] >= min_frames
                    and held_sec >= min_dur
                    and (now_ts - st["last_alert_time"]) >= rule.get("cooldown_sec", 15.0)
                ):
                    if unique_only and matched_tids:
                        st["track_alerted"].update(matched_tids)
                        if len(st["track_alerted"]) > 5000:
                            st["track_alerted"].clear()
                    alert_classes = rule["classes"] if absence_mode else sorted(set(matched))
                    effective_rule = rule
                    skip_ocr_alert = False
                    if rule.get("read_text") and matched_boxes and not absence_mode:
                        try:
                            from visionharness.runtime.ocr_reader import read_crop_text
                            ocr_txt, ocr_conf = read_crop_text(raw, matched_boxes[0])
                            norm_txt = ocr_txt.strip().upper()
                            excl = rule.get("ocr_exclude") or []
                            incl = rule.get("ocr_include") or []
                            if excl and norm_txt and any(ex in norm_txt for ex in excl):
                                skip_ocr_alert = True
                            elif incl and (not norm_txt or not any(inc in norm_txt for inc in incl)):
                                skip_ocr_alert = True
                            if ocr_txt:
                                self.last_ocr_text = ocr_txt
                                self.last_ocr_ts = now_ts
                                effective_rule = dict(rule)
                                effective_rule["label"] = f"{rule.get('label', 'OCR')} — [{ocr_txt}]"
                        except Exception as exc:
                            print(f"[LiveCameraWorker] OCR crop read warning: {exc}")
                    if skip_ocr_alert:
                        continue
                    self._trigger_rule_alert(
                        effective_rule,
                        st,
                        alert_classes,
                        len(matched),
                        now_ts,
                        get_alert_frame(),
                        track_ids=matched_tids,
                        raw_frame=raw,
                        box_xyxy=[float(v) for v in matched_boxes[0][:4]] if matched_boxes else None,
                    )

            # Update async YOLO inference FPS (display FPS is tracked in _display_loop)
            now = time.time()
            instant_infer_fps = 1.0 / (now - last_infer_t) if (now - last_infer_t) > 0 else 30.0
            last_infer_t = now
            self.infer_fps = round(self.infer_fps * fps_smoothing + instant_infer_fps * (1.0 - fps_smoothing), 1)

    def _trigger_rule_alert(
        self,
        rule: Dict[str, Any],
        st: Dict[str, Any],
        detected_classes: list,
        count: int,
        now_ts: float,
        annotated: np.ndarray,
        track_ids: Optional[List[int]] = None,
        raw_frame: Optional[np.ndarray] = None,
        box_xyxy: Optional[List[float]] = None,
    ) -> None:
        """Handle composable n8n-style event pipelines or two-stage VLM verification before committing an alert."""
        pipeline_steps = rule.get("pipeline") or []
        if pipeline_steps:
            if rule.get("line_trigger") and box_xyxy is not None:
                self._queue_track_pipeline(rule, st, detected_classes, now_ts, annotated, track_ids, raw_frame, box_xyxy)
                return
            if st.get("verifying"):
                return
            st["verifying"] = True
            frame_for_pipe = raw_frame.copy() if raw_frame is not None else annotated.copy()
            ann_copy = annotated.copy()
            box_copy = list(box_xyxy) if box_xyxy else None

            def _pipeline_task() -> None:
                try:
                    from visionharness.runtime.pipeline_runner import run_event_pipeline

                    passed, ctx = run_event_pipeline(
                        pipeline_steps,
                        frame=frame_for_pipe,
                        box_xyxy=box_copy,
                        rule_label=str(rule.get("label") or "Alert"),
                        detected_classes=detected_classes,
                        count=count,
                        card_callback=cards.append,
                    )
                    ctx["cards"] = cards
                    self._finish_pipeline(rule, st, detected_classes, count, now_ts, ann_copy, track_ids, passed, ctx)
                    st["last_alert_time"] = now_ts
                except Exception as exc:
                    self._record_pipeline_error(rule, now_ts, track_ids, detected_classes, count, exc)
                finally:
                    st["verifying"] = False

            cards = []
            threading.Thread(target=_pipeline_task, daemon=True).start()
            return

        verify_prompt = rule.get("verify_prompt")
        if verify_prompt:
            if st.get("verifying"):
                return
            st["verifying"] = True
            encoded, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if not encoded:
                st["verifying"] = False
                return
            jpg_bytes = jpg.tobytes()
            frame_copy = annotated.copy()

            def _vlm_task() -> None:
                try:
                    verdict = verify_alert_frame(jpg_bytes, verify_prompt)
                    if verdict.get("confirmed") is True:
                        self._commit_rule_alert(
                            rule,
                            st,
                            detected_classes,
                            count,
                            now_ts,
                            frame_copy,
                            track_ids=track_ids,
                            vlm_reason=verdict.get("reason"),
                        )
                    else:
                        st["last_alert_time"] = time.time() - max(0.0, float(rule.get("cooldown_sec", 15.0)) - 5.0)
                finally:
                    st["verifying"] = False

            threading.Thread(target=_vlm_task, daemon=True).start()
            return

        self._commit_rule_alert(rule, st, detected_classes, count, now_ts, annotated, track_ids=track_ids)

    def _queue_track_pipeline(self, rule, state, classes, timestamp, annotated, track_ids, raw, box):
        rule_id = rule["rule_id"]
        track_id = track_ids[0]
        with self.lock:
            if self._rule_states.get(rule_id) is not state:
                return
            queue = state.setdefault("crossing_queue", deque())
            pending = state.setdefault("crossing_pending", set())
            if track_id in pending:
                return
            if rule.get("unique_tracks_only") and track_id in state["track_alerted"]:
                return
            attempts = state.setdefault("track_attempts", {})
            if rule.get("per_track") and not rule.get("line_trigger"):
                if timestamp - attempts.get(track_id, 0) < rule["cooldown_sec"]:
                    return
            if len(queue) >= 24:
                state["crossing_dropped"] = state.get("crossing_dropped", 0) + 1
                return
            queue.append((classes, timestamp, annotated, track_id, raw, box))
            if rule.get("per_track") and not rule.get("line_trigger"):
                attempts[track_id] = timestamp
                if len(attempts) > 5000:
                    attempts.pop(next(iter(attempts)))
            pending.add(track_id)
            if state["verifying"]:
                return
            state["verifying"] = True

        def drain():
            from visionharness.runtime.pipeline_runner import MAX_TRACK_MEMORY_SECONDS, run_event_pipeline

            while True:
                with self.lock:
                    if not self.is_running or self._rule_states.get(rule_id) is not state or not queue:
                        queue.clear()
                        pending.clear()
                        state["verifying"] = False
                        return
                    event_classes, event_time, snapshot, event_track, frame, coordinates = queue.popleft()
                    memory = state.setdefault("track_memory", {})
                    remembered = {
                        key: seen for key, seen in memory.get(event_track, {}).items()
                        if 0 <= event_time - seen <= MAX_TRACK_MEMORY_SECONDS
                    }
                try:
                    cards = []
                    passed, result = run_event_pipeline(
                        rule["pipeline"], frame=frame, box_xyxy=coordinates,
                        rule_label=rule["label"], detected_classes=event_classes,
                        card_callback=cards.append,
                        event_timestamp=event_time,
                        track_memory=remembered,
                    )
                    result["cards"] = cards
                    completed = self._finish_pipeline(
                        rule, state, event_classes, 1, event_time, snapshot, [event_track], passed, result,
                    )
                    if result["track_memory"]:
                        with self.lock:
                            if self._rule_states.get(rule_id) is state:
                                memory.pop(event_track, None)
                                memory[event_track] = result["track_memory"]
                                if len(memory) > 1024:
                                    memory.pop(next(iter(memory)))
                    if completed and rule.get("unique_tracks_only"):
                        state["track_alerted"].add(event_track)
                        if len(state["track_alerted"]) > 5000:
                            state["track_alerted"].clear()
                except Exception as exc:
                    self._record_pipeline_error(rule, event_time, [event_track], event_classes, 1, exc)
                finally:
                    with self.lock:
                        pending.discard(event_track)

        threading.Thread(target=drain, daemon=True).start()

    def _record_pipeline_error(self, rule, timestamp, track_ids, classes, count, exc):
        from visionharness.core.workflow_runs import record_run

        print(f"[Workflow] Rule {rule['rule_id']} failed: {exc}")
        try:
            record_run(self.session_id, rule, timestamp, track_ids, classes, count, "error",
                       {"trace": [{"error": str(exc)}]})
        except Exception as store_error:
            print(f"[Workflow] Could not journal failure: {store_error}")

    def _finish_pipeline(self, rule, state, classes, count, timestamp, snapshot, track_ids, passed, result):
        from visionharness.core.workflow_runs import finish_alert, record_run

        with self.lock:
            if not self.is_running or self._rule_states.get(rule["rule_id"]) is not state:
                return False
            if passed and result.get("cards"):
                cards = {card["id"]: card for card in self.dashboard_cards}
                cards.update((card["id"], card) for card in result["cards"])
                self.dashboard_cards = list(cards.values())
        text = result.get("ocr_text") or None
        if text:
            self.last_ocr_text = text
            self.last_ocr_ts = time.time()
        saved_snapshot = False
        for trace, image in result.get("snapshots", []):
            trace.pop("planned", None)
            try:
                evidence_dir = os.path.join(ALERTS_DIR, "workflow-evidence")
                os.makedirs(evidence_dir, exist_ok=True)
                filename = f"{uuid.uuid4().hex}.jpg"
                path = os.path.join(evidence_dir, filename)
                encoded, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
                if not encoded:
                    raise OSError("Could not encode the workflow screenshot.")
                with open(path, "xb") as output:
                    output.write(jpeg.tobytes())
                trace.update(passed=True, image_url=f"/output/alerts/workflow-evidence/{filename}")
                saved_snapshot = True
            except (OSError, cv2.error) as exc:
                trace.update(passed=False, error=str(exc))
        should_alert = passed and (result.get("legacy_alert") or result.get("emit_alert"))
        has_error = any(step.get("error") for step in result["trace"])
        if should_alert:
            status = "alert_pending"
        elif has_error:
            status = "error"
        elif passed:
            status = "completed"
        else:
            status = "filtered"
        run_id = record_run(self.session_id, rule, timestamp, track_ids, classes, count, status, result)
        if should_alert:
            try:
                image = snapshot() if callable(snapshot) else snapshot
                alert_id = self._commit_rule_alert(
                    rule, state, classes, count, timestamp, image, track_ids=track_ids,
                    vlm_reason=result.get("vlm_reason") or None, ocr_text=text,
                )
            except Exception as exc:
                finish_alert(run_id, error=str(exc))
                return saved_snapshot or bool(result.get("logs"))
            finish_alert(run_id, alert_id=alert_id)
            return True
        return saved_snapshot or bool(result.get("logs"))

    def _commit_rule_alert(
        self,
        rule: Dict[str, Any],
        st: Dict[str, Any],
        detected_classes: list,
        count: int,
        now_ts: float,
        annotated: np.ndarray,
        track_ids: Optional[List[int]] = None,
        vlm_reason: Optional[str] = None,
        ocr_text: Optional[str] = None,
    ) -> str:
        """Persist an alert and return its ID."""
        st["last_alert_time"] = now_ts
        st["consecutive_hits"] = 0
        st["first_seen_time"] = None
        os.makedirs(ALERTS_DIR, exist_ok=True)
        ts_ms = int(now_ts * 1000)
        snap_name = f"alert_{self.session_id}_{ts_ms}_{uuid.uuid4().hex[:8]}.jpg"
        snap_path = os.path.join(ALERTS_DIR, snap_name)
        cv2.imwrite(snap_path, annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        event = add_alert(
            session_id=self.session_id,
            camera_label=self.spec.name or self.stream_url,
            detected_classes=detected_classes,
            count=count,
            rule_label=rule.get("label", ""),
            screenshot_url=f"/output/alerts/{snap_name}",
            screenshot_path=snap_path,
            zone_name=rule.get("zone_name"),
            rule_id=rule.get("rule_id"),
            vlm_reason=vlm_reason,
            track_ids=track_ids or [],
            ocr_text=ocr_text,
        )
        if rule.get("notify", True):
            dispatch_alert_notifications(event)

        if rule.get("record_clip", True):
            with self.lock:
                cutoff = now_ts - 7.2
                pre_frames = [sample for sample in self._clip_ring if sample[0] >= cutoff]
            threading.Thread(
                target=self._record_alert_clip,
                args=(event["id"], ts_ms, pre_frames),
                daemon=True,
            ).start()

        st["alerts_fired"] += 1
        max_a = rule.get("max_alerts")
        if max_a and st["alerts_fired"] >= max_a:
            self.remove_alert_rule(rule.get("rule_id", ""))
        return event["id"]

    def _record_alert_clip(self, alert_id: str, ts_ms: int, pre_frames: list, post_sec: float = 7.0) -> None:
        """Collect ~7s of post-event frames and encode a pre+post MP4 clip for the alert."""
        try:
            frames = list(pre_frames)
            end_t = time.time() + post_sec
            last_jb = frames[-1][1] if frames else None
            while self.is_running and time.time() < end_t:
                jb = self.get_latest_jpeg()
                if jb and jb is not last_jb:
                    frames.append((time.time(), jb))
                    last_jb = jb
                time.sleep(0.18)

            if len(frames) < 3:
                return

            first = cv2.imdecode(np.frombuffer(frames[0][1], dtype=np.uint8), cv2.IMREAD_COLOR)
            if first is None:
                return
            h, w = first.shape[:2]
            clip_name = f"clip_{alert_id}.mp4"
            clip_path = os.path.join(ALERTS_DIR, clip_name)
            clip_fps = 5.5
            fourcc = cv2.VideoWriter_fourcc(*"avc1")
            writer = cv2.VideoWriter(clip_path, fourcc, clip_fps, (w, h))
            if not writer.isOpened():
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(clip_path, fourcc, clip_fps, (w, h))
            if not writer.isOpened():
                return

            written_frames = 0
            for index, (_, jb) in enumerate(frames):
                next_ts = frames[index + 1][0] if index + 1 < len(frames) else min(end_t, time.time())
                until_frame = round((next_ts - frames[0][0]) * clip_fps)
                if until_frame <= written_frames:
                    continue
                img = cv2.imdecode(np.frombuffer(jb, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    if img.shape[:2] != (h, w):
                        img = cv2.resize(img, (w, h))
                    while written_frames < until_frame:
                        writer.write(img)
                        written_frames += 1
            writer.release()

            if os.path.exists(clip_path) and os.path.getsize(clip_path) > 1024:
                update_alert(
                    alert_id,
                    {"clip_url": f"/output/alerts/{clip_name}", "clip_path": clip_path},
                )
        except Exception as exc:
            print(f"[AlertClip] Failed to encode clip for {alert_id}: {exc}")

    def _render_hud(self, frame: np.ndarray):
        """Draws top-left telemetry HUD card."""
        with self.lock:
            preview_fps = self._preview_fps()
        hud_lines = [
            ("Live Footfall", str(self.total_entered), (46, 213, 115)),
            ("Current In Zone", str(self.current_inside), (56, 189, 248)),
            ("Peak Occupancy", str(self.peak_occupancy), (255, 177, 66)),
            ("Active Tracks", str(self.active_tracks), (200, 205, 215)),
            ("Preview FPS", f"{preview_fps}", (160, 170, 185)),
        ]
        if self.line_zones or (self.in_count + self.out_count) > 0:
            hud_lines.append(("Line In / Out", f"{self.in_count} / {self.out_count}", (52, 211, 153)))

        pad_x, pad_y = 12, 10
        line_h = 20
        box_w = 210
        box_h = pad_y * 2 + len(hud_lines) * line_h
        x1, y1 = 16, 16
        x2, y2 = x1 + box_w, y1 + box_h

        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (18, 20, 24), -1)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (55, 60, 70), 1)
        cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

        cur_y = y1 + pad_y + 14
        for label, val_text, color in hud_lines:
            cv2.putText(frame, label, (x1 + pad_x, cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (190, 195, 205), 1, cv2.LINE_AA)
            (vw, _), _ = cv2.getTextSize(val_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2)
            cv2.putText(frame, val_text, (x2 - pad_x - vw, cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2, cv2.LINE_AA)
            cur_y += line_h

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self.lock:
            return self.last_jpeg_bytes

    def preview_event_pipeline(self, pipeline, classes, *, object_crop):
        from visionharness.runtime.pipeline_runner import run_event_pipeline

        with self.lock:
            frame = self._last_inferred_frame
            detections = self._last_detections
            names = self.model.names if self.model is not None else {}
        if frame is None or detections is None:
            return {"status": "waiting_for_sample", "message": "The detector has not produced a frame yet."}
        if not isinstance(names, dict):
            names = dict(enumerate(names))
        indices = [
            index for index, class_id in enumerate(detections.class_id if detections.class_id is not None else [])
            if str(names.get(int(class_id), "")).lower() in classes
        ]
        if object_crop and not indices:
            return {"status": "waiting_for_sample", "message": "No matching object in the latest inferred frame."}
        box = None
        if object_crop:
            index = max(indices, key=lambda i: detections.confidence[i]) if detections.confidence is not None else indices[0]
            box = detections.xyxy[index].tolist()
        cards = []
        passed, result = run_event_pipeline(
            pipeline, frame=frame, box_xyxy=box, detected_classes=classes,
            count=1 if object_crop else len(indices), card_callback=cards.append,
            event_timestamp=time.time(),
        )
        return {
            "status": "previewed",
            "sample_passed": passed,
            "would_alert": passed and bool(result.get("legacy_alert") or result.get("emit_alert")),
            "logs": result["logs"],
            "cards": cards,
            "trace": result["trace"],
            "scope": "Latest inferred frame with empty track memory. This previews processing steps without evaluating the live trigger or writing outputs.",
        }

    def read_current_ocr(self, min_conf: float = 0.45) -> Dict[str, Any]:
        """Run on-demand OCR on the latest raw frame of this live stream."""
        with self.lock:
            frame = self.last_raw_frame.copy() if self.last_raw_frame is not None else None
        if frame is None:
            return {"error": "No frame captured yet on this stream."}
        from visionharness.runtime.ocr_reader import is_ocr_available, read_text

        if not is_ocr_available():
            return {"error": "rapidocr-onnxruntime is not installed."}
        res = read_text(frame, min_conf=min_conf)
        if res.get("text"):
            self.last_ocr_text = str(res["text"])
            self.last_ocr_ts = time.time()
        return res

    def _preview_fps(self) -> float:
        cutoff = time.monotonic() - PREVIEW_FPS_WINDOW_S
        frames = sum(completed_at > cutoff for completed_at in self._preview_frame_times)
        return round(frames / PREVIEW_FPS_WINDOW_S, 1)

    def get_telemetry(self) -> Dict[str, Any]:
        with self.lock:
            preview_overlay_mode = self.preview_overlay_mode
            if preview_overlay_mode is None:
                output = self.spec.output
                if output.draw_tracking_ids or output.draw_trails:
                    preview_overlay_mode = "full"
                else:
                    preview_overlay_mode = "boxes" if output.draw_bounding_boxes else "off"
            return {
                "session_id": self.session_id,
                "camera_label": (self.spec.name if self.spec and self.spec.name else self.stream_url),
                "stream_url": self.stream_url,
                "is_connected": self.is_connected,
                "is_running": self.is_running,
                "health_status": self.health_status,
                "last_frame_age_sec": round(max(0.0, time.time() - self.last_frame_time), 1),
                "fps": self._preview_fps(),
                "infer_fps": self.infer_fps,
                "preview_overlay_mode": preview_overlay_mode,
                "preview_sync": self.preview_sync,
                "preview_timing_ms": {stage: round(ms, 2) for stage, ms in self._preview_timing_ms.items()},
                "detect_stride": self.detect_stride,
                "live_imgsz": self.live_imgsz,
                "runtime_backend": self._model_handle.runtime_backend if self._model_handle else "pytorch",
                "total_frames": self.total_frames,
                "active_tracks": self.active_tracks,
                "unique_tracks": len(self.unique_track_ids),
                "model": self._loaded_model_name or (self.spec.detector.model if self.spec and self.spec.detector else ""),
                "detector_classes": list(self.spec.detector.classes or []) if self.spec and self.spec.detector else [],
                "detector_confidence": float(self.spec.detector.confidence) if self.spec and self.spec.detector else 0.25,
                "zone_names": list(self.polygon_zone_names),
                "has_zones": len(self.polygon_zones) > 0,
                "has_lines": len(self.line_zones) > 0,
                "zone_dwell_sec": self.zone_dwell_sec,
                "zone_absent_sec": self.zone_absent_sec,
                "last_ocr_text": self.last_ocr_text,
                "dashboard_cards": list(self.dashboard_cards),
                "rules_count": len(self.alert_rules),
                "crossing_pipeline_dropped": sum(state.get("crossing_dropped", 0) for state in self._rule_states.values()),
                "alert_rules": list(self.alert_rules),
                "total_entered": self.total_entered,
                "current_inside": self.current_inside,
                "peak_occupancy": self.peak_occupancy,
                "in_count": self.in_count,
                "out_count": self.out_count,
                "motion_gate": self._motion_gate_enabled(),
                "motion_skipped_frames": self.motion_skipped_frames,
                "nvr_enabled": self._nvr_enabled(),
            }

    def _dispatch_whatsapp_alert(self, count: int, frame: np.ndarray):
        """Dispatches an asynchronous WhatsApp alert to the local Baileys bridge."""
        def _send():
            try:
                import urllib.request
                import json
                import os
                
                os.makedirs("output/alerts", exist_ok=True)
                snapshot_file = f"output/alerts/alert_{self.session_id}_{int(time.time())}.jpg"
                cv2.imwrite(snapshot_file, frame)

                payload = {
                    "recipient": "923178761858",
                    "text": f"🚨 *VisionOps CCTV Alert: Intrusion Detected*\n\nTarget breach detected: {count} active object(s) inside monitored zone.\nTimestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\nCamera: CAM-01 (Live Stream)",
                    "image_path": os.path.abspath(snapshot_file)
                }
                
                req = urllib.request.Request(
                    "http://localhost:3005/api/whatsapp/send-alert",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"}
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    pass
            except Exception as e:
                pass  # Silently skip if WhatsApp bridge is offline or unlinked

        t = threading.Thread(target=_send, daemon=True)
        t.start()

    def stop(self):
        self.is_running = False
        self._preview_flow_event.set()
        if self._nvr_recorder is not None:
            self._nvr_recorder.close()
            self._nvr_recorder = None
        if self.grabber_thread and self.grabber_thread.is_alive():
            self.grabber_thread.join(timeout=1.0)
        if self.inference_thread and self.inference_thread.is_alive():
            self.inference_thread.join(timeout=1.0)
        if self._preview_flow_thread and self._preview_flow_thread.is_alive():
            self._preview_flow_thread.join(timeout=1.0)


class LiveStreamRegistry:
    """Registry managing active camera streams across the server."""
    _streams: Dict[str, LiveCameraWorker] = {}

    @classmethod
    def get_or_create(cls, session_id: str, stream_url: str, spec: Optional[WorkflowSpec] = None) -> LiveCameraWorker:
        if session_id in cls._streams:
            worker = cls._streams[session_id]
            if worker.stream_url != stream_url:
                worker.stop()
                worker = LiveCameraWorker(session_id, stream_url, spec)
                cls._streams[session_id] = worker
            return worker
        worker = LiveCameraWorker(session_id, stream_url, spec)
        cls._streams[session_id] = worker
        return worker

    @classmethod
    def get(cls, session_id: str) -> Optional[LiveCameraWorker]:
        return cls._streams.get(session_id)

    @classmethod
    def list_all(cls) -> List[Dict[str, Any]]:
        """Return telemetry + health snapshots for all active camera streams (Multi-Cam Wall)."""
        return [w.get_telemetry() for w in list(cls._streams.values())]

    @classmethod
    def stop(cls, session_id: str):
        if session_id in cls._streams:
            cls._streams[session_id].stop()
            del cls._streams[session_id]
