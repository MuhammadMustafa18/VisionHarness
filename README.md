<div align="center">

<img src="./images/LOGO.png" alt="VisionOps Logo" width="160" />

# VisionOps (VisionHarness)

**Autonomous AI Computer Vision Agent & Real-Time CCTV Intelligence Platform.**  
An open-source, self-hosted agentic platform that turns natural language into verified computer vision workflows with spatial grounding, real-time live streaming, and instant WhatsApp security dispatch.

*Free & Open Source · Zero Cloud Subscription · Bring Your Own Model · Real-Time Local Execution*

[Download Desktop App (Windows)](https://github.com/MuhammadMustafa18/VisionHarness/releases/latest) · [24/7 Cloud VPS Guide](./docs/ORACLE_CLOUD_VPS.md) · [See It in Action](#see-it-in-action) · [Try a Prompt](#try-a-prompt) · [Features & Capabilities](#features--capabilities) · [WhatsApp Alert Bridge](#whatsapp-alert-dispatcher-baileys) · [Get Started](#get-started) · [Architecture](#how-it-works) · [Build from Source](#build-from-source)

---

<br />

<img src="./images/cctv%20window%202.png" alt="VisionOps Studio Hero Interface" width="100%" />

*VisionOps Studio: Autonomous multi-model reasoning, interactive polygon editor, live CCTV telemetry HUD, and WhatsApp alert dispatcher.*

</div>

<br />

## Overview

Give VisionOps a video file, webcam, or RTSP security camera stream, describe what you want in plain English, and let the agent configure, visually ground, verify, and monitor the scene in real time.

**Your hardware is the vision computer.** Detection (YOLOv8 / YOLO11), multi-object association (ByteTrack / BoT-SORT), spatial geometry (Polygon Zones & Tripwire Lines), video decoding, and alerting run locally on your machine. No mandatory enterprise SaaS contracts or closed-source platform locks.

VisionOps is free, open-source software. Language model inference uses standard OpenAI-compatible or Anthropic-compatible endpoints (Gemini, Claude, DeepSeek, local vLLM/Ollama). Model keys and video frames stay on your device unless sent to your chosen LLM/VLM for initial spatial scene grounding.

---

## What's New in v0.2

- **1-Click Desktop Installer (Windows):** Standalone Tauri + Next.js desktop app with bundled Python CV sidecar and Pi/ACP agent bridge — download the `.exe` or `.msi` from [GitHub Releases](https://github.com/MuhammadMustafa18/VisionHarness/releases/latest) with zero terminal setup.
- **Subscription-Powered Agent (ACP) & BYOK:** Bring your existing **Antigravity**, **Claude Code**, or **Codex** subscription via Agent Client Protocol (ACP) — or BYOK (OpenAI/Anthropic/Gemini/Ollama) — with live collapsible **Thinking / Thought** and tool-call observability in chat.
- **OpenVINO Intel GPU (`xpu`) + COCO INT8 + Live Performance Controls:** Automatic OpenVINO/ONNX export & caching in `ModelPool` (with COCO-only INT8 quantization via `nncf`), decoupled display/inference threading, live **Detect stride (`1x`/`2x`/`3x`)** & **Input size (`320`/`480`/`640`)** controls, and hardware auto-profiles (`Lite`/`Standard`/`Full`).
- **Live Workflows:** Pi can save drafts, validate and preview pipelines, and arm rules that process each tracked object, branch on results, log events, or send alerts. Inspect traces and export records to CSV. [Live workflow guide](docs/LIVE_WORKFLOWS.md)
- **On-Demand & Triggered RapidOCR:** Lightweight ONNX OCR (`read_ocr` tool + `ocr_exclude` allowlists / `ocr_include` watchlists) for license plates, signs, and labels.
- **"Find This" Reference-Image Matching & Fall Detection:** Upload a face or appearance photo directly in chat (`+`) to match & label (`MATCH: <Name>`) tracked people/objects/vehicles, plus `horizontal_only` posture filtering for fall / man-down alerts.
- **On-the-Fly Community Models (Hugging Face + Roboflow Universe):** Search, download, and hot-swap custom `.pt` weights (fire/smoke, PPE, plates, defects) or open-vocabulary **YOLO-World** without restarting the stream.
- **Dynamic Liquid Glass Widget Strip & Inline OpenUI Charts:** Live metric cards below the stream (Live Count, Line Crossing `in`/`out`/`net`, Zone Dwell/Absence Stopwatch, Armed Rules / Last OCR, and agent-pinned custom cards) + hourly `by_hour` footfall charts rendered inline in chat via **OpenUI**.
- **14s Event Clips, Rolling 24/7 NVR & Multi-Channel Alerts:** Pre/post-event MP4 clips, rolling 24/7 NVR segment recorder, WhatsApp (Baileys QR pairing), Telegram, Discord, and Webhook dispatch.
- **1-Line 24/7 Cloud VPS + Phone Access:** Deploy on Oracle Cloud / Linux via `scripts/install_vps.sh`, pair in 1 click with `python -m visionharness.pair` (`visionharness://pair?...`), and control from desktop or phone. See [docs/ORACLE_CLOUD_VPS.md](./docs/ORACLE_CLOUD_VPS.md).

---

## See It in Action

<div align="center">
  <img src="./images/cctv%20window.png" alt="Live CCTV Stream with In-Video HUD Telemetry" width="100%" />
  <p><em>Live CCTV stream monitoring with active in-video HUD telemetry (Footfall, Occupancy, Tracks, FPS) and right-side Copilot drawer.</em></p>
</div>

---

## Features & Capabilities

<div align="center">
  <img src="./images/main-window-1.png" alt="VisionOps Main Studio & Natural Language Chat" width="100%" />
</div>

### Try a Prompt
- *"Count how many people enter and exit through the front doorway and show me an hourly footfall bar chart."*
- *"Alert me whenever a car enters, read its number plate, and ignore LEA-123 and LHR-456."*
- *"Alert me if someone falls and stays down for more than 10 seconds."*
- *"Alert me once per unique person not wearing a yellow construction helmet."*
- *"Upload a reference photo via `+` → Alert me when this person/car enters the gate."*

The vision agent decomposes requests, maps user concepts to detector classes, checks spatial orientation, and presents verified execution plans before running inference.

---

### What Your Vision Agent Can Do

| Capability | In VisionOps (VisionHarness) |
| :--- | :--- |
| **Natural Language to CV (ACP + BYOK)** | Conversational agent powered by Antigravity / Claude Code / Codex (ACP) or BYOK turns plain English into deterministic live workflows & composable pipelines. |
| **On-the-Fly Community Models** | Searches & hot-swaps YOLO `.pt` weights from **Hugging Face** and **Roboflow Universe** (plus **YOLO-World**), auto-exporting to **OpenVINO** (Intel GPU/CPU + COCO INT8). |
| **Composable Event Pipelines** | Use model inference, OCR, visual verification, conditions, and track memory to create logs, dashboards, and alerts from live events. |
| **Interactive Geometry Editor** | Drag polygon vertices, ignore/exclusion masks, and direction-aware tripwire lines (`in`/`out`/`both`) directly on live streams with border/fill sliders. |
| **Live Stream Ingestion** | RTSP CCTV (TCP + sub-stream rewrite), IP Webcams, USB cameras, auto-looping YouTube URLs (`yt-dlp`), local MP4s, and browser tab sharing. |
| **RapidOCR & Reference Matching** | On-demand/triggered ONNX OCR (`RapidOCR` with allowlist/watchlist) and visual "Find This" face/appearance matching (`MATCH: <Name>` boxes). |
| **Dynamic Widget Strip & OpenUI Charts** | Liquid Glass telemetry cards below the stream (Live Count, Line Crossing, Dwell/Absence Stopwatch) + inline **OpenUI** charts & tables in chat. |
| **24/7 NVR, Clips & Instant Alerts** | 14s pre/post-event MP4 clips, rolling 24/7 NVR recording, Alerts gallery, and WhatsApp (Baileys QR), Telegram, Discord, & Webhook dispatch. |

---

## Interactive Geometry & Spatial Grounding

Before running automated tracking, VisionOps lets you inspect, confirm, or reshape the proposed spatial zones right on your video:

<div align="center">
  <img src="./images/edit-polygons.png" alt="Interactive Polygon Zone Editor on Video Stream" width="100%" />
  <p><em>Interactive Geometry Editor: Drag vertices, define tripwire lines, and set entry/exit direction triggers with complete audit logging.</em></p>
</div>

---

## Automated Workflow Execution & Metrics

When you approve a workflow, the engine executes deterministic tracking and renders verified bounding boxes, persistent IDs, and aggregate operational metrics:

<div align="center">
  <img src="./images/main-window-2.png" alt="Workflow Analytics & Output Visualization" width="100%" />
  <p><em>Processed video preview with live track histories, directional crossing counts, and summary statistics.</em></p>
</div>

---

## WhatsApp Alert Dispatcher (Baileys)

VisionOps includes a local Baileys microservice running on the WhatsApp Web Multi-Device protocol:

<div align="center">
  <img src="./images/image-1.png" alt="WhatsApp QR Code Pairing Dialog" width="90%" />
  <p><em>In-App WhatsApp Pairing: Scan the QR code once with your phone to link your personal WhatsApp account in seconds.</em></p>
</div>

- **Scan & Go**: Open the **Alerts** tab in VisionOps, scan the pairing QR code with your phone (**Settings → Linked Devices → Link a Device**), and you're paired in seconds.
- **Message Yourself**: Alerts can be sent directly to your own personal "You" chat — no second SIM or phone required.
- **Custom Groups & Numbers**: Route breach alerts to a family WhatsApp group or security team JID.
- **Snapshot Proof**: Dispatches both rich text details (timestamp, camera name, object counts) and the exact high-res video frame of the intrusion.
- **Anti-Spam Throttling**: Built-in 45-second debounce window prevents notification flooding.
- **1-Click Disconnect**: Log out and clear credentials from local storage at any time with a single click.

<div align="center">
  <img src="./images/sample_intrusion.png" alt="Sample Intrusion Snapshot Frame" width="90%" />
  <p><em>Real-Time Intrusion Alert: Exact snapshot frame captured and transmitted directly to WhatsApp when a zone boundary is breached.</em></p>
</div>

---

## How It Works

```mermaid
flowchart TD
    User["User Prompt / CCTV Stream"] --> Agent["ReAct Vision Agent (Antigravity SDK)"]
    Agent --> VLM["VLM Scene Grounder (Perspective & Spatial Zones)"]
    VLM --> Editor["Interactive Canvas Geometry Editor"]
    Editor --> Engine["Vision Runtime Engine (YOLO + ByteTrack)"]
    Engine --> HUD["In-Video Telemetry HUD & Live MJPEG Stream"]
    Engine -->|"Breach Triggered"| Alert["FastAPI Alert Dispatcher"]
    Alert --> Baileys["Baileys WhatsApp Bridge (Local Node.js)"]
    Baileys --> Phone["Your WhatsApp Phone / Security Group 📱"]
```

### What is Local vs. Cloud?

| Runs Locally on Your Machine | Uses Your Chosen API / Network |
| :--- | :--- |
| YOLOv8 / YOLO11 object detection & inference | Language model reasoning (OpenAI, Anthropic, Gemini, or local Ollama) |
| ByteTrack multi-object persistent tracking | Initial VLM scene perspective grounding |
| Spatial polygon geometry & line crossing logic | WhatsApp Web socket communication |
| OpenCV video decoding & MJPEG streaming | Remote RTSP / IP camera network feed |
| Baileys WhatsApp credential storage & bridge | Optional public webhooks |

---

## Get Started

> [!WARNING]  
> **VisionOps v0.2 Beta**: Active development release. Please report edge cases, model questions, or stream connection issues on GitHub Issues!

### Prerequisites
- **Python**: 3.10+
- **Node.js**: 18.0+
- **GPU (Optional)**: NVIDIA GPU with CUDA support for accelerated inference (CPU fallback supported).

---

### Step 1: Clone the Repository
```bash
git clone https://github.com/MuhammadMustafa18/VisionHarness.git
cd VisionHarness
```

### Step 2: Set Up Python Backend
```bash
# Create and activate virtual environment
python -m venv venv

# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install Python requirements
pip install -r requirements.txt
```

### Step 3: Configure Environment Variables
Copy `.env.example` to `.env` and add your model provider keys:
```bash
cp .env.example .env
```
```env
ANTHROPIC_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
ANTHROPIC_AUTH_TOKEN=your_gemini_or_openai_api_key_here
ANTHROPIC_MODEL=mimo-v2.6-flash
```

### Step 4: Install WhatsApp Bridge & Frontend Dependencies
```bash
# Install Baileys WhatsApp Bridge
cd services/whatsapp-bridge
npm install
cd ../..

# Install Web Frontend
cd web
npm install
cd ..
```

---

## Running the Application

Start the three companion services (or run each in a dedicated terminal):

```bash
# Terminal 1: FastAPI Vision Engine & API
python -m uvicorn visionharness.server:app --port 8000

# Terminal 2: WhatsApp Baileys Alert Bridge
node services/whatsapp-bridge/server.js

# Terminal 3: Next.js Studio Frontend
cd web && npm run dev
```

Open your browser at **[http://localhost:3000](http://localhost:3000)**.

---

## Connecting a Camera

### Option 1: Phone as Camera (Recommended for Quick Demo)
1. Install **IP Webcam** (Android) or **IP Camera Lite** (iOS) on your phone.
2. Connect your phone and PC to the same Wi-Fi network.
3. Start the server on the app. It will display a local address (e.g., `http://192.168.1.45:8080`).
4. In VisionOps, click **Videos** or **Live Streams** in the sidebar, paste:
   ```text
   http://192.168.1.45:8080/video
   ```
5. Click **Connect Camera** — the scene is grounded instantly and live telemetry begins!

### Option 2: Physical CCTV Camera (RTSP)
Enter the RTSP stream URL of your security camera:
```text
rtsp://admin:password@192.168.1.100:554/stream1
```

### Option 3: Virtual CCTV (Local Video File)
Paste any local video path to simulate a surveillance feed:
```text
output/demo_vlm_hud_video.mp4
```

---

## Comparison

| Feature / Metric | VisionOps (VisionHarness) | Traditional Enterprise CCTV | Cloud Video AI SaaS |
| :--- | :--- | :--- | :--- |
| **Pricing** | **$0 / Free & Open Source** | $500–$5,000+ per camera license | $0.10–$0.50 per stream minute |
| **Setup Time** | **< 3 minutes** | Weeks of NVR / proprietary setup | Cloud ingestion setup & bandwidth costs |
| **Interaction** | **Natural Language Copilot** | Hardcoded rigid rule menus | Complex JSON API configurations |
| **Mobile Alerts** | **Direct WhatsApp + Snapshot** | SMS (paid) or Proprietary App | Email / Webhook only |
| **Camera Support** | **RTSP, Phone IP Webcam, USB, MP4** | Vendor-locked IP cameras | Cloud-compatible streams only |
| **Data Privacy** | **Local execution on your hardware** | Local NVR hardware | Stream leaves premises to third-party cloud |

---

## Project Structure

```text
VisionHarness/
├── visionharness/               # Core Python Engine
│   ├── agent/                   # ReAct Agent loop, tools, and VLM grounding
│   ├── runtime/                 # Live camera worker, zero-lag grabber & YOLO engine
│   ├── core/                    # Session stores, schemas, and specs
│   └── server.py                # FastAPI endpoints (SSE streams, sessions, telemetry)
├── services/
│   └── whatsapp-bridge/         # Baileys WhatsApp microservice (Node.js)
├── web/                         # Next.js Studio Frontend
│   ├── components/              # Interactive GeometryEditor, chat drawers, telemetry
│   └── pages/                   # Flow-inspired minimalist Studio canvas
├── images/                      # Documentation screenshots, assets & sample test images
├── uploads/                     # Uploaded user video footage
└── output/                      # Rendered video outputs & alert snapshot crops
```

---

## Build from Source & Verification

To verify frontend TypeScript types and Turbopack builds:
```bash
cd web
npm run build
```

To run test suites:
```bash
pytest tests/
```

---

## License & Credits

VisionOps (VisionHarness) is open-source software licensed under the **[MIT License](LICENSE)**.

Built with:
- **[Ultralytics YOLO](https://github.com/ultralytics/ultralytics)** — Object detection & segmentation.
- **[Supervision](https://github.com/roboflow/supervision)** — Spatial analytics, polygon zones, and annotators.
- **[Baileys](https://github.com/WhiskeySockets/Baileys)** — WhatsApp Web Multi-Device protocol engine.
- **[Next.js](https://nextjs.org/) & [Tailwind CSS](https://tailwindcss.com/)** — Studio frontend.
- **[FastAPI](https://fastapi.tiangolo.com/) & [OpenCV](https://opencv.org/)** — Real-time backend streaming and inference.

---

## Author & Contact

Created by **Muhammad Mustafa**. For inquiries, contributions, and discussions:

- **GitHub**: [@MuhammadMustafa18](https://github.com/MuhammadMustafa18)
- **Repository**: [https://github.com/MuhammadMustafa18/VisionHarness](https://github.com/MuhammadMustafa18/VisionHarness)
