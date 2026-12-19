# VisionHarness Hybrid Rust Inference + On-Demand `.pt` Converter Spec

**Status:** Draft / Architecture Proposal  
**Target:** VisionHarness Desktop (`v0.3.0+`) & Edge Deployments  
**Baseline:** Python `ultralytics` + PyTorch + OpenVINO sidecar (`410 MB` installer, `~500–800 MB` RAM)

---

## 1. Executive Summary & Honest Tradeoffs

This spec defines how to replace VisionHarness's hot per-frame CV loop (`live_stream.py` + `model_pool.py` + `ocr_reader.py`) with a **Rust inference worker** powered by [`ultralytics/inference`](https://github.com/ultralytics/inference), while keeping an **on-demand Python `.pt` converter** for custom Hugging Face / Roboflow weights and YOLO-World.

### What we gain
| Dimension | Current (Python Sidecar) | Proposed (Rust CV Engine + On-Demand Converter) |
|---|---|---|
| **Installer size** | ~410 MB (PyInstaller + PyTorch + OpenCV) | **~35–60 MB** base installer |
| **Idle / per-camera RAM** | ~500–800 MB | **~80–180 MB** |
| **Single-camera FPS (i7-8550U)** | ~5–9 FPS (`yolo11n`, OpenVINO `xpu` @ 480) | **~6–11 FPS** (+10–20% from zero Python glue + `yolo26n` NMS-free) |
| **Multi-camera scaling (4–8 cams)** | GIL contention in decode/track/draw | **True multi-core parallelism** (zero GIL) |
| **Startup time** | ~4–8 s (PyInstaller unpack + Torch import) | **< 1 s** |

### What it costs
1. **Not a 5× single-camera FPS jump:** Neural network math still runs in OpenVINO / ONNX Runtime C++/OpenCL kernels. Rust removes ~15–25 ms of Python/OpenCV/Supervision glue per frame.
2. **No native `.pt` loading in Rust:** Requires an on-demand Python converter (downloaded only when a user loads a raw `.pt` file).
3. **No native YOLO-World in Rust:** Open-vocabulary text prompts still require the on-demand Python pack (or a cloud endpoint).
4. **Engineering maintenance:** Two runtimes to maintain (Rust CV worker + Python/Node control plane) and an IPC boundary between them.
5. **License:** `ultralytics/inference` is **AGPL-3.0** (same commercial license requirement as Python `ultralytics` for closed-source distribution).

---

## 2. Feature Parity Matrix

| VisionHarness Feature | In `ultralytics/inference`? | Strategy in Hybrid Architecture |
|---|---|---|
| YOLO Detection (v8, v11, **v26**) | Yes (native) | Handled directly by Rust engine (`yolo26n.onnx` / OpenVINO IR default) |
| Segmentation, Pose, OBB, Classify | Yes (native) | Handled directly by Rust engine |
| ByteTrack / BoT-SORT / Ultralytics Tracker | Yes (native Rust) | Handled directly by Rust engine |
| Intel OpenVINO (`xpu`/`cpu`), CUDA, TensorRT, DirectML | Yes (`openvino-native`, `cuda`, `directml`) | Selected automatically via hardware probe |
| Scene Text OCR | Yes (PaddleOCR built-in) | Replaces `rapidocr-onnxruntime` |
| Line Crossing, Polygon Zones, Dwell/Absence Timers, `horizontal_only` Fall Posture | **No** | Pure-math evaluator (~400 LOC) running on Rust track output (Phase 1: in control plane; Phase 2: native Rust) |
| Velocity Extrapolation (`2x`/`3x` stride) | **No** | Implemented natively in Rust display loop |
| Raw `.pt` Models (HF / Roboflow) | **No** | **On-Demand Python Converter** exports `.pt → .onnx` / OpenVINO IR once and caches locally |
| YOLO-World (open-vocab prompts) | **No** | Runs via on-demand Python pack when explicitly requested |
| Reference-Image Matching (`reference_matcher.py`) | **No** | Phase 1: control plane on track crops; Phase 2: ONNX MobileNet/CLIP embedder in Rust |
| YouTube Streams (`yt-dlp`) | **No** | Resolve direct stream URL via bundled `yt-dlp` binary, pass HTTP/HLS URL to Rust engine |
| AI Agent, Alerts, Composable Pipelines (`pipeline_runner.py`), VLM Verifier, WhatsApp, NVR, OpenUI | **No** (app layer) | Unchanged — stays in control plane |

---

## 3. Target Architecture

```mermaid
flowchart LR
    UI["Next.js + Tauri Desktop UI"] -->|HTTP / MJPEG / SSE| CP["Control Plane<br/>(Alerts, Pipelines, VLM, Agent, DB)"]
    UI -->|Direct MJPEG / WebRTC| RE["Rust CV Engine<br/>(ultralytics-inference + OpenVINO/ORT)"]
    CP -->|Local IPC / HTTP :8001| RE
    RE -->|Track Events + Crops| CP
    CP -->|Only on raw .pt / YOLO-World| CONV["On-Demand Python Converter<br/>(~/.visionharness/converter-venv)"]
    CONV -->|Cached .onnx / .xml| CACHE["Model Cache<br/>(~/.visionharness/models/)"]
    CACHE --> RE
```

### Component Breakdown

#### A. Rust CV Engine (`crates/vh-cv-engine` or inside `web/src-tauri`)
* **Crate dependency:** `ultralytics-inference` with features:
  * Windows: `video`, `track`, `openvino-native`, `directml` (plus optional `cuda` build flavor)
  * macOS: `video`, `track`, `coreml`
  * Linux: `video`, `track`, `openvino-native`, `cuda`
* **Responsibilities:**
  1. Open RTSP / HTTP / MP4 / USB webcam streams (`video` feature / FFmpeg).
  2. Run `YOLOModel` inference + native tracker (`ultralytics-tracker` or `bytetrack`) with configurable `imgsz` (`320`/`480`/`640`), `conf`, `classes`, and `detect_stride` (`1x`/`2x`/`3x`).
  3. Velocity-extrapolated box overlay + MJPEG frame encoding on a decoupled display thread.
  4. Emit lightweight structured track events (`frame_id`, `ts`, `tracks: [{id, cls, conf, xyxy}]`, `infer_fps`, `runtime_backend`) over local IPC/HTTP.
  5. Expose on-demand crop + PaddleOCR endpoint for alert/pipeline triggers.

#### B. Model Cache & Registry (`~/.visionharness/models/`)
* Directory layout:
  ```text
  models/
  ├── builtin/
  │   ├── yolo26n.onnx
  │   └── yolo26n_openvino_int8_480/
  ├── converted/
  │   └── <sha256_of_pt>/
  │       ├── model.onnx
  │       ├── model_openvino_fp16/
  │       └── meta.json  # {source_url, classes, imgsz, converted_at}
  └── manifest.json
  ```
* Default COCO models (`yolo26n`, `yolo11n`) ship as pre-exported ONNX / OpenVINO IR — **zero Python required on first launch**.

#### C. On-Demand Python `.pt` Converter (`~/.visionharness/converter/`)
* **Not bundled in the installer.**
* Triggered *only* when:
  1. User downloads a `.pt` model from Hugging Face or Roboflow (`load_custom_model`), or
  2. User explicitly requests open-vocabulary `YOLO-World`.
* **Install flow (first time only):**
  1. UI shows a non-blocking progress banner: *"Installing Model Converter (one-time ~250 MB download)..."*
  2. Downloads standalone `uv` + portable Python 3.12 (`python-build-standalone`) into `~/.visionharness/converter/`.
  3. Runs `uv pip install torch --index-url https://download.pytorch.org/whl/cpu` + `ultralytics` + `onnx` + `onnxslim` (+ `openvino` if Intel).
* **Conversion flow (per `.pt` file):**
  1. Compute SHA-256 of `.pt`; if `converted/<hash>/model.onnx` exists, skip immediately.
  2. Run isolated subprocess:
     ```bash
     converter-python -m vh_convert --input model.pt --out converted/<hash>/ --imgsz 480 --format onnx,openvino --fp16
     ```
  3. Write `meta.json` (class names, task, input size) and delete raw `.pt` if user enables disk cleanup.
  4. Hand converted `.onnx` / `.xml` path to the Rust CV Engine.

---

## 4. Local Engine IPC Contract (`127.0.0.1:8001`)

To keep the migration incremental, the Rust CV Engine exposes a minimal local HTTP/WebSocket API matching VisionHarness's existing `LiveStreamManager` semantics:

* `POST /streams` — Start camera `{session_id, source, model_path, classes, conf, imgsz, stride, device}`
* `PATCH /streams/{id}/config` — Hot-update `classes`, `conf`, `imgsz`, `stride`, `show_boxes`, `device` (without resetting geometry/counts)
* `DELETE /streams/{id}` — Stop camera and release decoder + model handle
* `GET /streams/{id}/mjpeg` — Decoupled MJPEG stream for `<img src=...>` in UI
* `GET /streams/{id}/snapshot.jpg` — Instant JPEG grab for VLM / alerts
* `WS /streams/{id}/tracks` — Real-time JSON track stream (`tracks`, `infer_fps`, `stream_fps`, `runtime_backend`)
* `POST /ocr` — Run built-in PaddleOCR on a crop or `{session_id, track_id}`

---

## 5. Phased Rollout Plan

### Phase 0 — Zero-Rewrite Quick Win (1 day, Python)
* Benchmark `yolo26n.pt` (OpenVINO `xpu` @ 480) on `shop.mp4` in our existing Python `venv` (`ultralytics 8.4.218`).
* If faster than `yolo11n`, switch default COCO model in `visionharness/runtime/model_pool.py` to `yolo26n.pt` immediately.

### Phase 1 — Standalone Rust CV Worker (`vh-cv-engine`) (1–2 weeks)
* Create `crates/vh-cv-engine` using `ultralytics-inference` (`video`, `track`, `openvino-native`).
* Implement `/streams`, `/mjpeg`, `/tracks`, `/ocr` endpoints and velocity-extrapolated box rendering.
* Add a feature flag `VISIONHARNESS_ENGINE=rust|python` in `visionharness/server.py` so both engines can be A/B tested side by side.
* Keep line-crossing, zone dwell/absence, fall posture, alerts, VLM, and composable pipelines in the existing control plane consuming `WS /streams/{id}/tracks`.

### Phase 2 — On-Demand `.pt` Converter + Thin Installer (1 week)
* Build `vh_convert` CLI + `uv` bootstrapper in Tauri (`web/src-tauri/src/converter.rs`).
* Add first-run progress UI in `web/components/SettingsModal.tsx` and the live banner.
* Remove PyTorch/Ultralytics from the base Tauri Windows/macOS installer (`410 MB → ~50 MB`).

### Phase 3 — Native Geometry & Tauri Embedding (Optional, v1.0)
* Port line-crossing / polygon zone / dwell math into Rust so zero per-frame JSON crosses IPC unless an alert fires.
* Embed `vh-cv-engine` directly inside `web/src-tauri` as a Rust library instead of a sidecar binary.

---

## 6. Acceptance Criteria
1. **Installer size:** Windows `.exe` installer drops from `410 MB` to `< 70 MB` without Python/PyTorch bundled.
2. **Feature parity:** All existing live workflows (line crossing, dwell/absence timers, fall posture, Hide/Show boxes without count reset, OCR, VLM pipelines, Roboflow/HF `.pt` loading) pass end-to-end tests.
3. **Performance:** On Intel i7-8550U (`shop.mp4`, `480px`), Rust engine matches or beats Python OpenVINO FPS with `< 200 MB` RAM and zero box-blinking or lag at `2x` stride.
4. **Multi-camera:** 4 simultaneous 720p streams run with linear CPU scaling and no UI stutter.
