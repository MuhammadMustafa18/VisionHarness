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
import datetime
import threading
from typing import Optional, Dict, Any, Generator
import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

from visionharness.core.spec import WorkflowSpec, Point2D
from visionharness.core.alert_store import add_alert, ALERTS_DIR
from visionharness.core.event_log import log_event
from visionharness.core.live_state import save_live_stream_state, update_live_alert_rule, remove_live_stream_state
from visionharness.agent.grounding import ground_scene_with_vlm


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
        return True
    cur = now_time or datetime.datetime.now().time()
    if start_t <= end_t:
        return start_t <= cur <= end_t
    return cur >= start_t or cur <= end_t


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
        self.live_imgsz = int(os.getenv("VISIONHARNESS_LIVE_IMGSZ", "480"))
        
        # Telemetry metrics
        self.fps = 0.0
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
        self.grabber_thread: Optional[threading.Thread] = None
        self.inference_thread: Optional[threading.Thread] = None

        # Tracking state
        self.model: Optional[YOLO] = None
        self._loaded_model_name: str = ""
        self.tracker = None
        self.polygon_zones = []
        self.polygon_annotators = []
        self.line_zones = []
        self.line_annotators = []
        self.box_annotator = None
        self.label_annotator = None
        self.trace_annotator = None
        self.zone_visitor_frames = {}
        self.last_wa_alert_time = 0.0

        # Real-time object alert rule (armed via chat / set_alert_rule)
        self.alert_rule: Optional[Dict[str, Any]] = None
        self.last_rule_alert_time = 0.0
        self.rule_consecutive_hits = 0
        self.rule_first_seen_time: Optional[float] = None
        self.rule_alerts_fired = 0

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
        line_trigger: Optional[str] = None,
        min_count: int = 1,
        alert_on_absence: bool = False,
        active_hours: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Arm a real-time object detection alert rule on this live stream."""
        norm_classes = [str(c).strip().lower() for c in classes if str(c).strip()]
        lt = line_trigger.strip().lower() if isinstance(line_trigger, str) and line_trigger.strip() else None
        if lt not in ("in", "out", "both"):
            lt = None
        with self.lock:
            self.alert_rule = {
                "classes": norm_classes,
                "cooldown_sec": max(2.0, float(cooldown_sec)),
                "label": label or f"Alert on {', '.join(norm_classes)}",
                "min_confidence": max(0.1, min(0.99, float(min_confidence))),
                "min_consecutive_frames": max(1, int(min_consecutive_frames)),
                "min_duration_sec": max(0.0, float(min_duration_sec)),
                "max_alerts": int(max_alerts) if max_alerts and int(max_alerts) > 0 else None,
                "zone_only": bool(zone_only),
                "line_trigger": lt,
                "min_count": max(1, int(min_count)),
                "alert_on_absence": bool(alert_on_absence),
                "active_hours": active_hours if isinstance(active_hours, dict) and active_hours.get("start") and active_hours.get("end") else None,
            }
            self.last_rule_alert_time = 0.0
            self.rule_consecutive_hits = 0
            self.rule_first_seen_time = None
            self.rule_alerts_fired = 0
            # Focus YOLO detector strictly on the alerted classes (no distracting extra boxes)
            if self.spec and self.spec.detector:
                self.spec.detector.classes = list(norm_classes)
        update_live_alert_rule(self.session_id, self.alert_rule)
        return self.alert_rule

    def clear_alert_rule(self) -> None:
        with self.lock:
            self.alert_rule = None
            self.rule_consecutive_hits = 0
        update_live_alert_rule(self.session_id, None)

    def connect_and_capture_snapshot(self) -> Optional[np.ndarray]:
        """Attempts connection and captures a single sharp snapshot frame."""
        # Check if stream_url is integer index (webcam)
        source = int(self.stream_url) if str(self.stream_url).isdigit() else self.stream_url
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            return None

        snapshot = None
        # Read a couple frames to let exposure / auto-gain settle
        for _ in range(5):
            ret, frame = cap.read()
            if ret and frame is not None:
                snapshot = frame
                break

        cap.release()
        if snapshot is not None:
            self.last_raw_frame = snapshot
            self.is_connected = True
        return snapshot

    def start(self):
        """Starts live frame grabber and inference loops."""
        if self.is_running:
            return
        self.is_running = True

        # Initialize detector & annotators
        model_name = self.spec.detector.model or "yolo11n.pt"
        if model_name == "yolo11n.pt" and not os.path.exists(model_name) and os.path.exists("yolov8n.pt"):
            model_name = "yolov8n.pt"
        self.model = YOLO(model_name)
        self._loaded_model_name = model_name
        if "world" in model_name.lower() and self.spec.detector.classes:
            try:
                self.model.set_classes(list(self.spec.detector.classes))
            except Exception:
                pass
        
        self.box_annotator = sv.BoxAnnotator(thickness=2)
        self.label_annotator = sv.LabelAnnotator(text_scale=0.45, text_padding=4)
        self.trace_annotator = sv.TraceAnnotator(trace_length=30, thickness=2)

        self._setup_geometry()

        # Start continuous frame grabber thread (unless frames are pushed via HTTP/tab share)
        if self.stream_url != "push":
            save_live_stream_state(self.session_id, self.stream_url, self.alert_rule)
            self.grabber_thread = threading.Thread(target=self._frame_grabber_loop, daemon=True)
            self.grabber_thread.start()

        # Start inference processing thread
        self.inference_thread = threading.Thread(target=self._inference_loop, daemon=True)
        self.inference_thread.start()

    def push_frame_bytes(self, jpeg_bytes: bytes) -> bool:
        """Accept a JPEG-encoded frame pushed from the browser (e.g. Share Tab)."""
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return False
        with self.lock:
            self.last_raw_frame = frame
            self._frame_seq += 1
            self.is_connected = True
        return True

    def hot_swap_model(self, model_path: str, classes: Optional[list] = None) -> Dict[str, Any]:
        """Load a custom YOLO or YOLO-World model and hot-swap it onto this live stream."""
        new_model = YOLO(model_path)
        clean_classes = [str(c).strip() for c in (classes or []) if str(c).strip()]
        if "world" in model_path.lower() and clean_classes:
            new_model.set_classes(clean_classes)
        native_names = list(new_model.names.values()) if isinstance(new_model.names, dict) else list(new_model.names or [])
        with self.lock:
            self.model = new_model
            self._loaded_model_name = model_path
            if self.spec and self.spec.detector:
                self.spec.detector.model = model_path
                self.spec.detector.classes = clean_classes if clean_classes else [str(n) for n in native_names[:20]]
        return {
            "status": "loaded",
            "model": model_path,
            "classes": list(self.spec.detector.classes) if self.spec and self.spec.detector else [],
            "model_class_names": [str(n) for n in native_names[:30]],
        }

    def update_spec(self, new_spec: WorkflowSpec):
        """Updates active tracking geometry and parameters on the fly (hot-swapping model if changed)."""
        target_model = new_spec.detector.model if new_spec and new_spec.detector else ""
        if target_model and self.is_running and target_model != self._loaded_model_name:
            try:
                new_model = YOLO(target_model)
                if "world" in target_model.lower() and new_spec.detector.classes:
                    new_model.set_classes(list(new_spec.detector.classes))
                with self.lock:
                    self.model = new_model
                    self._loaded_model_name = target_model
            except Exception as exc:
                print(f"[LiveCameraWorker] Failed to hot-swap model '{target_model}': {exc}")
        with self.lock:
            self.spec = new_spec
            self._setup_geometry()

    def _setup_geometry(self):
        """Builds spatial zones/lines with current frame dimensions."""
        if self.last_raw_frame is None:
            w, h = 1280, 720
        else:
            h, w = self.last_raw_frame.shape[:2]

        self.polygon_zones = []
        self.polygon_annotators = []
        self.line_zones = []
        self.line_annotators = []

        # Polygon zones
        if self.spec.zones:
            for z in self.spec.zones:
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
                self.polygon_annotators.append((pza_clear, pza_breach))

        # Line crossing counters
        if self.spec.lines:
            for l in self.spec.lines:
                sx = int(l.start.x * w) if l.start.x <= 1.0 else int(l.start.x)
                sy = int(l.start.y * h) if l.start.y <= 1.0 else int(l.start.y)
                ex = int(l.end.x * w) if l.end.x <= 1.0 else int(l.end.x)
                ey = int(l.end.y * h) if l.end.y <= 1.0 else int(l.end.y)
                lz = sv.LineZone(start=sv.Point(sx, sy), end=sv.Point(ex, ey))
                lza = sv.LineZoneAnnotator(thickness=2, text_scale=0.5)
                self.line_zones.append(lz)
                self.line_annotators.append(lza)

    def _open_capture(self, source):
        """Open VideoCapture with TCP RTSP transport and bounded timeouts."""
        if isinstance(source, str) and (source.startswith("rtsp://") or source.startswith("http://") or source.startswith("https://")):
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;5000000"
            cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000)
        else:
            cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _frame_grabber_loop(self):
        """Continuous grabber loop with auto-reconnect on dropped RTSP/HTTP streams."""
        source = int(self.stream_url) if str(self.stream_url).isdigit() else self.stream_url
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

            ret, frame = cap.read()
            if not ret or frame is None:
                # If reading from a looped video file, loop back to start
                if isinstance(source, str) and os.path.exists(source):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    time.sleep(0.03)
                    continue
                consecutive_failures += 1
                if consecutive_failures >= 10:
                    # Stream dropped/stalled — release and reconnect cleanly
                    self.is_connected = False
                    cap.release()
                    time.sleep(1.5)
                    cap = self._open_capture(source)
                    consecutive_failures = 0
                else:
                    time.sleep(0.1)
                continue

            consecutive_failures = 0
            with self.lock:
                self.last_raw_frame = frame
                self._frame_seq += 1
                self.is_connected = True

        cap.release()

    def _inference_loop(self):
        """Runs YOLO detection + ByteTrack on the latest available frame."""
        last_t = time.time()
        fps_smoothing = 0.9

        while self.is_running:
            raw = None
            with self.lock:
                if self.last_raw_frame is not None and self._frame_seq != self._last_processed_seq:
                    raw = self.last_raw_frame.copy()
                    self._last_processed_seq = self._frame_seq

            if raw is None:
                time.sleep(0.02)
                continue

            # Class mapping
            class_ids = None
            if self.spec.detector.classes and self.model:
                name_to_id = {v.lower(): k for k, v in self.model.names.items()}
                c_ids = [name_to_id[c.lower()] for c in self.spec.detector.classes if c.lower() in name_to_id]
                if c_ids:
                    class_ids = c_ids

            # YOLO inference + CCTV-tuned ByteTrack (imgsz=480 default for sharper occluded CCTV detection)
            tracker_cfg = os.path.join(os.path.dirname(__file__), "bytetrack_cctv.yaml")
            if not os.path.exists(tracker_cfg):
                tracker_cfg = "bytetrack.yaml"
            results = self.model.track(
                raw,
                persist=True,
                tracker=tracker_cfg,
                imgsz=self.live_imgsz,
                conf=self.spec.detector.confidence,
                classes=class_ids,
                verbose=False
            )[0]

            detections = sv.Detections.from_ultralytics(results)
            active_tids = []
            primary_cls = (self.spec.detector.classes[0] if self.spec and self.spec.detector and self.spec.detector.classes else "object")
            if detections.tracker_id is not None:
                for idx_t, tid in enumerate(detections.tracker_id):
                    tid_int = int(tid)
                    active_tids.append(tid_int)
                    if tid_int not in self.unique_track_ids:
                        self.unique_track_ids.add(tid_int)
                        cls_name = primary_cls
                        if detections.class_id is not None and idx_t < len(detections.class_id) and self.model:
                            cls_name = str(self.model.names.get(int(detections.class_id[idx_t]), primary_cls)).lower()
                        log_event(self.session_id, "new_track", object_class=cls_name, count=1, meta={"track_id": tid_int})

            # Spatial trigger checks
            prev_entered = self.total_entered
            cur_inside_count = 0
            in_any_zone = np.zeros(len(detections), dtype=bool) if len(detections) > 0 else np.zeros(0, dtype=bool)
            if self.polygon_zones:
                for pz in self.polygon_zones:
                    is_in = pz.trigger(detections=detections)
                    if is_in is not None:
                        in_any_zone |= np.asarray(is_in, dtype=bool)
                        cur_inside_count += int(np.sum(is_in))
                        if detections.tracker_id is not None:
                            for inside, tid_val in zip(is_in, detections.tracker_id):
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

            # WhatsApp Alert Trigger Hook (Throttle: at most 1 alert every 45 seconds)
            if cur_inside_count > 0 and (time.time() - self.last_wa_alert_time) > 45:
                self.last_wa_alert_time = time.time()
                self._dispatch_whatsapp_alert(cur_inside_count, raw)

            prev_in = self.in_count
            prev_out = self.out_count
            total_in = 0
            total_out = 0
            for lz in self.line_zones:
                lz.trigger(detections=detections)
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

            # Annotate Frame
            annotated = raw.copy()

            if self.trace_annotator and detections.tracker_id is not None:
                annotated = self.trace_annotator.annotate(scene=annotated, detections=detections)
            if self.box_annotator:
                annotated = self.box_annotator.annotate(scene=annotated, detections=detections)
            if self.label_annotator and len(detections) > 0:
                labels = []
                for idx_l in range(len(detections)):
                    cls_name = primary_cls
                    if detections.class_id is not None and idx_l < len(detections.class_id) and self.model:
                        cls_name = str(self.model.names.get(int(detections.class_id[idx_l]), primary_cls))
                    if detections.tracker_id is not None and idx_l < len(detections.tracker_id):
                        labels.append(f"{cls_name} #{int(detections.tracker_id[idx_l])}")
                    else:
                        labels.append(cls_name)
                annotated = self.label_annotator.annotate(scene=annotated, detections=detections, labels=labels)

            # Polygon / Line overlays (red polygon on breach, emerald when clear)
            for pz, (pza_clear, pza_breach) in zip(self.polygon_zones, self.polygon_annotators):
                pza = pza_breach if cur_inside_count > 0 else pza_clear
                annotated = pza.annotate(scene=annotated)
            for lz, lza in zip(self.line_zones, self.line_annotators):
                annotated = lza.annotate(frame=annotated, line_counter=lz)

            # Render In-Video Telemetry HUD (Top-Left)
            self._render_hud(annotated)

            # Real-time Alert Rule check (active_hours, line crossing, zone-scoped, confidence + dwell time)
            rule = self.alert_rule
            if rule and rule.get("classes"):
                if not is_within_active_hours(rule.get("active_hours")):
                    self.rule_consecutive_hits = 0
                    self.rule_first_seen_time = None
                else:
                    now_ts = time.time()
                    lt = rule.get("line_trigger")
                    if lt and self.line_zones:
                        crossed = (
                            (lt in ("in", "both") and delta_in > 0)
                            or (lt in ("out", "both") and delta_out > 0)
                        )
                        if crossed and (now_ts - self.last_rule_alert_time) >= rule.get("cooldown_sec", 15.0):
                            crossing_count = (delta_in if lt == "in" else delta_out if lt == "out" else (delta_in + delta_out))
                            self._save_rule_alert(rule, rule["classes"], max(1, crossing_count), now_ts, annotated)
                    elif self.model:
                        target_set = set(rule["classes"])
                        min_conf = float(rule.get("min_confidence", 0.55))
                        min_frames = int(rule.get("min_consecutive_frames", 3))
                        min_cnt = max(1, int(rule.get("min_count", 1)))
                        absence_mode = bool(rule.get("alert_on_absence", False))
                        zone_only = bool(rule.get("zone_only")) and bool(self.polygon_zones)
                        matched = []
                        if detections.class_id is not None and len(detections.class_id) > 0:
                            confs = detections.confidence if detections.confidence is not None else [1.0] * len(detections.class_id)
                            for idx_d, (cid, conf) in enumerate(zip(detections.class_id, confs)):
                                if zone_only and (idx_d >= len(in_any_zone) or not in_any_zone[idx_d]):
                                    continue
                                cname = str(self.model.names.get(int(cid), "")).lower()
                                if cname in target_set and float(conf) >= min_conf:
                                    matched.append(cname)

                        condition_met = (len(matched) < min_cnt) if absence_mode else (len(matched) >= min_cnt)
                        if condition_met:
                            self.rule_consecutive_hits += 1
                            if self.rule_first_seen_time is None:
                                self.rule_first_seen_time = now_ts
                        else:
                            self.rule_consecutive_hits = 0
                            self.rule_first_seen_time = None

                        min_dur = float(rule.get("min_duration_sec", 0.0))
                        held_sec = (now_ts - self.rule_first_seen_time) if self.rule_first_seen_time is not None else 0.0

                        if (
                            condition_met
                            and self.rule_consecutive_hits >= min_frames
                            and held_sec >= min_dur
                            and (now_ts - self.last_rule_alert_time) >= rule.get("cooldown_sec", 15.0)
                        ):
                            alert_classes = rule["classes"] if absence_mode else sorted(set(matched))
                            self._save_rule_alert(rule, alert_classes, len(matched), now_ts, annotated)

            # Calculate FPS
            now = time.time()
            instant_fps = 1.0 / (now - last_t) if (now - last_t) > 0 else 30.0
            last_t = now
            self.fps = round(self.fps * fps_smoothing + instant_fps * (1.0 - fps_smoothing), 1)
            self.total_frames += 1

            # Encode to JPEG for MJPEG stream
            _, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 68])
            with self.lock:
                self.last_annotated_frame = annotated
                self.last_jpeg_bytes = jpeg.tobytes()

            time.sleep(0.01)

    def _save_rule_alert(
        self,
        rule: Dict[str, Any],
        detected_classes: list,
        count: int,
        now_ts: float,
        annotated: np.ndarray,
    ) -> None:
        """Persist an annotated alert screenshot and handle cooldown / max_alerts."""
        self.last_rule_alert_time = now_ts
        self.rule_consecutive_hits = 0
        self.rule_first_seen_time = None
        os.makedirs(ALERTS_DIR, exist_ok=True)
        snap_name = f"alert_{self.session_id}_{int(now_ts * 1000)}.jpg"
        snap_path = os.path.join(ALERTS_DIR, snap_name)
        cv2.imwrite(snap_path, annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        add_alert(
            session_id=self.session_id,
            camera_label=self.spec.name or self.stream_url,
            detected_classes=detected_classes,
            count=count,
            rule_label=rule.get("label", ""),
            screenshot_url=f"/output/alerts/{snap_name}",
            screenshot_path=snap_path,
        )
        self.rule_alerts_fired += 1
        max_a = rule.get("max_alerts")
        if max_a and self.rule_alerts_fired >= max_a:
            self.clear_alert_rule()

    def _render_hud(self, frame: np.ndarray):
        """Draws top-left telemetry HUD card."""
        hud_lines = [
            ("Live Footfall", str(self.total_entered), (46, 213, 115)),
            ("Current In Zone", str(self.current_inside), (56, 189, 248)),
            ("Peak Occupancy", str(self.peak_occupancy), (255, 177, 66)),
            ("Active Tracks", str(self.active_tracks), (200, 205, 215)),
            ("Live FPS", f"{self.fps}", (160, 170, 185)),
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

    def get_telemetry(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "session_id": self.session_id,
                "is_connected": self.is_connected,
                "is_running": self.is_running,
                "fps": self.fps,
                "total_frames": self.total_frames,
                "active_tracks": self.active_tracks,
                "unique_tracks": len(self.unique_track_ids),
                "model": self._loaded_model_name or (self.spec.detector.model if self.spec and self.spec.detector else ""),
                "detector_classes": list(self.spec.detector.classes or []) if self.spec and self.spec.detector else [],
                "total_entered": self.total_entered,
                "current_inside": self.current_inside,
                "peak_occupancy": self.peak_occupancy,
                "in_count": self.in_count,
                "out_count": self.out_count,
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
        if self.grabber_thread and self.grabber_thread.is_alive():
            self.grabber_thread.join(timeout=1.0)
        if self.inference_thread and self.inference_thread.is_alive():
            self.inference_thread.join(timeout=1.0)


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
    def stop(cls, session_id: str):
        if session_id in cls._streams:
            cls._streams[session_id].stop()
            del cls._streams[session_id]
