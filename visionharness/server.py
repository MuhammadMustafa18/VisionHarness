"""FastAPI Backend Server for VisionHarness.

Provides endpoints for:
- Authentication & System Status (Google Account vs API Key)
- Component Registry Exploration
- Natural Language Workflow Planning
- Workflow Specification Management
- Video Upload & Inference Execution
- Streaming/Serving Annotated Video Output
"""

import os
import json
import time
import shutil
import asyncio
from typing import Dict, Any, Optional, List
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from visionharness.agent.auth import get_auth_status, GoogleAccountBridge
from visionharness.agent.planner import plan_workflow
from visionharness.agent.grounding import ground_scene_with_vlm, stream_ground_scene_with_vlm
from visionharness.registry.components import search_components, get_component, REGISTRY
from visionharness.core.spec import (
    WorkflowSpec,
    DetectorConfig,
    TrackerConfig,
    LineCrossingConfig,
    ZoneConfig,
    Point2D,
    WorkflowOutputConfig,
)
from visionharness.runtime.engine import VisionRuntime, VideoSource
from visionharness.runtime.live_stream import LiveCameraWorker, LiveStreamRegistry, PreviewOverlayMode
from visionharness.core.session_store import SessionStore, ChatMessage, SessionMetadata
from visionharness.core.alert_store import list_alerts, clear_alerts
from visionharness.core.live_state import remove_live_stream_state, load_all_live_states
from visionharness.core.diagram import generate_pipeline_svg

app = FastAPI(title="VisionHarness API", version="0.1.0")

# Enable CORS for Next.js frontend & remote VPS clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _optional_api_token_auth(request: Request, call_next):
    """When VISIONHARNESS_API_TOKEN is set (e.g. on a remote VPS), require Bearer or ?token= auth."""
    expected = (os.getenv("VISIONHARNESS_API_TOKEN") or "").strip()
    if not expected or request.method == "OPTIONS":
        return await call_next(request)

    path = request.url.path
    # Allow unauthenticated health probe on /api/status (it never leaks secrets)
    if path == "/api/status":
        return await call_next(request)

    if path.startswith("/api/") or path.startswith("/output/") or path.startswith("/uploads/"):
        import hmac

        auth_header = request.headers.get("authorization") or ""
        provided = ""
        if auth_header.lower().startswith("bearer "):
            provided = auth_header[7:].strip()
        if not provided:
            provided = (request.query_params.get("token") or "").strip()

        if not provided or not hmac.compare_digest(provided, expected):
            from fastapi.responses import JSONResponse

            return JSONResponse(
                status_code=401,
                content={"detail": "Unauthorized: invalid or missing VISIONHARNESS_API_TOKEN"},
            )

    return await call_next(request)

# Directories
# VISIONHARNESS_DATA_DIR lets the desktop build keep all writable state in the
# user's app-data folder instead of next to the installed binary.
DATA_DIR = os.getenv("VISIONHARNESS_DATA_DIR", ".")
WORKFLOWS_DIR = os.getenv("VISIONHARNESS_WORKFLOWS_DIR", os.path.join(DATA_DIR, "workflows"))
OUTPUTS_DIR = os.getenv("VISIONHARNESS_OUTPUTS_DIR", os.path.join(DATA_DIR, "output"))
UPLOADS_DIR = os.getenv("VISIONHARNESS_UPLOADS_DIR", os.path.join(DATA_DIR, "uploads"))

for d in [WORKFLOWS_DIR, OUTPUTS_DIR, UPLOADS_DIR]:
    os.makedirs(d, exist_ok=True)

# Mount outputs and uploads for direct video playback & thumbnail previews
app.mount("/output", StaticFiles(directory=OUTPUTS_DIR), name="output")
app.mount("/uploads", StaticFiles(directory=UPLOADS_DIR), name="uploads")

# Live pipeline progress for /api/run/progress/{workflow_id}
ACTIVE_PIPELINE_PROGRESS: Dict[str, Any] = {}


@app.get("/api/run/progress/{workflow_id}")
def get_pipeline_progress(workflow_id: str):
    """Pollable live progress endpoint for active pipeline execution."""
    return ACTIVE_PIPELINE_PROGRESS.get(workflow_id, {"status": "idle", "progress_pct": 0})


class PlanRequest(BaseModel):
    prompt: str
    session_id: Optional[str] = "wf_store_people_counter"
    auth_mode: Optional[str] = "auto"  # 'google_account', 'api_key', 'auto'
    context_has_video: Optional[bool] = False
    last_video_name: Optional[str] = None
    last_inference_stats: Optional[Dict[str, Any]] = None


@app.get("/api/sessions")
def list_sessions():
    """List all saved chat sessions."""
    return SessionStore.list_sessions()


@app.get("/api/sessions/{session_id}/messages")
def get_session_messages(session_id: str):
    """Retrieve all chat messages for a session."""
    return SessionStore.get_messages(session_id)


@app.post("/api/sessions")
def create_session(meta: SessionMetadata):
    """Create a new chat session."""
    return SessionStore.get_or_create_session(meta.id, meta.name, meta.folder)


@app.post("/api/sessions/{session_id}/messages")
def append_message(session_id: str, message: ChatMessage):
    """Append a message to a session."""
    return SessionStore.append_message(session_id, message)


@app.get("/api/sessions/{session_id}/workspace")
def get_workspace(session_id: str):
    """Retrieve the persisted active workspace state for a session."""
    ws = SessionStore.get_workspace(session_id)
    if ws is None:
        return {}
    return ws


@app.put("/api/sessions/{session_id}/workspace")
def save_workspace(session_id: str, body: Dict[str, Any]):
    """Persist the active workspace state (spec, geometry, stats, video paths) for a session."""
    SessionStore.save_workspace(session_id, body)
    return {"status": "saved"}


@app.post("/api/sessions/{session_id}/reset")
def reset_session(session_id: str):
    """Reset Pi bridge and native harness context for a session so it starts fresh."""
    import urllib.request
    try:
        req = urllib.request.Request(
            f"{PI_BRIDGE_URL.rstrip('/')}/session/reset",
            data=json.dumps({"session_id": session_id}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=5).read()
    except Exception:
        pass
    HARNESS.reset_session(session_id)
    return {"status": "reset", "session_id": session_id}


@app.get("/api/status")
def status():
    """Return backend status, active auth mode, and hardware compatibility profile."""
    auth = get_auth_status()
    from visionharness.runtime.system_compat import get_system_profile

    return {
        "status": "ready",
        "version": "0.1.0",
        "auth": auth,
        "auth_required": bool((os.getenv("VISIONHARNESS_API_TOKEN") or "").strip()),
        "hardware": get_system_profile(),
    }


from visionharness.agent.tools import execute_vision_tool
from visionharness.harness import NativeAgentHarness

PI_BRIDGE_URL = os.getenv("PI_BRIDGE_URL", "http://127.0.0.1:8787")
HARNESS = NativeAgentHarness()


@app.get("/api/harness/status")
def harness_status():
    """Return NativeAgentHarness runtime diagnostics, active turns, and registered tools."""
    return HARNESS.get_status()


class ToolExecRequest(BaseModel):
    input: Dict[str, Any] = {}
    workspace: Dict[str, Any] = {}


@app.post("/api/tools/{tool_name}")
def execute_tool_endpoint(tool_name: str, req: ToolExecRequest):
    """Internal tool execution endpoint called by the Pi agent bridge."""
    workspace = dict(req.workspace or {})
    output = execute_vision_tool(tool_name, req.input or {}, workspace)
    return {"output": output, "workspace": workspace}


@app.post("/api/upload")
async def upload_video_once(video: UploadFile = File(...)):
    """Upload footage once, save to disk, and return persistent path and preview url."""
    safe_filename = video.filename.replace(" ", "_") if video.filename else "footage.mp4"
    save_name = f"upload_{int(time.time())}_{safe_filename}"
    target_path = os.path.join(UPLOADS_DIR, save_name)
    with open(target_path, "wb") as f_out:
        shutil.copyfileobj(video.file, f_out)

    return {
        "video_path": target_path,
        "video_name": safe_filename,
        "video_url": f"/uploads/{save_name}"
    }


class ProviderConfigRequest(BaseModel):
    provider: Optional[str] = None  # "pi" | "antigravity" | "native"
    antigravity_model: Optional[str] = None
    anthropic_base_url: Optional[str] = None
    anthropic_auth_token: Optional[str] = None
    anthropic_model: Optional[str] = None
    gemini_api_key: Optional[str] = None
    gemini_model: Optional[str] = None


def _resolve_env_path() -> str:
    data_dir = os.getenv("VISIONHARNESS_DATA_DIR")
    if data_dir and os.path.isdir(data_dir):
        return os.path.join(data_dir, ".env")
    return os.path.join(".", ".env")


def _upsert_env_keys(updates: Dict[str, str]) -> str:
    env_path = _resolve_env_path()
    lines: List[str] = []
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()

    remaining = {k: v for k, v in updates.items() if v is not None}
    out_lines: List[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k = stripped.split("=", 1)[0].strip()
            if k in remaining:
                out_lines.append(f"{k}={remaining.pop(k)}")
                continue
        out_lines.append(line)
    for k, v in remaining.items():
        out_lines.append(f"{k}={v}")

    os.makedirs(os.path.dirname(os.path.abspath(env_path)), exist_ok=True)
    with open(env_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")

    for k, v in updates.items():
        if v is not None:
            os.environ[k] = v
    return env_path


@app.get("/api/providers")
def get_providers_status(refresh: bool = False):
    """Return available agent providers, active provider, agy ACP detection, and BYOK status."""
    import urllib.request

    active_provider = os.getenv("VISIONHARNESS_PROVIDER", "pi").strip().lower()
    agy_info: Dict[str, Any] = {"installed": False, "authenticated": False, "binary": None, "version": None}
    bridge_online = False

    try:
        qs = "?refresh=1" if refresh else ""
        req = urllib.request.Request(f"{PI_BRIDGE_URL.rstrip('/')}/providers/status{qs}", method="GET")
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            bridge_online = True
            if isinstance(data.get("antigravity"), dict):
                agy_info = data["antigravity"]
    except Exception:
        # Fallback local check for agy even if bridge is offline
        agy_bin = shutil.which("agy")
        if not agy_bin and os.name == "nt":
            cand = os.path.join(os.getenv("LOCALAPPDATA", ""), "agy", "bin", "agy.exe")
            if os.path.exists(cand):
                agy_bin = cand
        if agy_bin:
            agy_info = {"installed": True, "binary": agy_bin, "version": None}

    return {
        "active_provider": active_provider,
        "bridge_online": bridge_online,
        "antigravity": {
            **agy_info,
            "selected_model": os.getenv("VISIONHARNESS_AGY_MODEL", ""),
        },
        "byok": {
            "anthropic_base_url": os.getenv("ANTHROPIC_BASE_URL", ""),
            "anthropic_model": os.getenv("ANTHROPIC_MODEL", ""),
            "has_anthropic_key": bool(os.getenv("ANTHROPIC_AUTH_TOKEN") or os.getenv("ANTHROPIC_API_KEY")),
            "gemini_model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            "has_gemini_key": bool(os.getenv("GEMINI_API_KEY")),
        },
        "env_path": _resolve_env_path(),
    }


@app.post("/api/providers/config")
def save_provider_config(cfg: ProviderConfigRequest):
    """Save active provider (pi | antigravity | native) and optional BYOK keys to .env and hot-reload."""
    import urllib.request

    updates: Dict[str, str] = {}
    if cfg.provider and cfg.provider.strip().lower() in ("pi", "antigravity", "native"):
        updates["VISIONHARNESS_PROVIDER"] = cfg.provider.strip().lower()
    if cfg.antigravity_model is not None:
        updates["VISIONHARNESS_AGY_MODEL"] = cfg.antigravity_model.strip()
    if cfg.anthropic_base_url is not None and cfg.anthropic_base_url.strip():
        updates["ANTHROPIC_BASE_URL"] = cfg.anthropic_base_url.strip()
    if cfg.anthropic_auth_token is not None and cfg.anthropic_auth_token.strip():
        updates["ANTHROPIC_AUTH_TOKEN"] = cfg.anthropic_auth_token.strip()
    if cfg.anthropic_model is not None and cfg.anthropic_model.strip():
        updates["ANTHROPIC_MODEL"] = cfg.anthropic_model.strip()
    if cfg.gemini_api_key is not None and cfg.gemini_api_key.strip():
        updates["GEMINI_API_KEY"] = cfg.gemini_api_key.strip()
    if cfg.gemini_model is not None and cfg.gemini_model.strip():
        updates["GEMINI_MODEL"] = cfg.gemini_model.strip()

    env_path = _upsert_env_keys(updates)

    # Notify Pi/ACP bridge to hot-reload .env
    try:
        req = urllib.request.Request(
            f"{PI_BRIDGE_URL.rstrip('/')}/providers/reload",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=4).read()
    except Exception:
        pass

    return {
        "status": "saved",
        "active_provider": os.getenv("VISIONHARNESS_PROVIDER", "pi").strip().lower(),
        "env_path": env_path,
    }


@app.post("/api/providers/antigravity/login")
def trigger_antigravity_login():
    """Launch `agy acp --login` so the user can sign in once with their Google Antigravity account."""
    import urllib.request

    try:
        req = urllib.request.Request(
            f"{PI_BRIDGE_URL.rstrip('/')}/providers/antigravity/login",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Failed to launch Antigravity login: {e}")


class AgentChatRequest(BaseModel):
    session_id: str
    prompt: str
    workspace: Optional[Dict[str, Any]] = None
    provider: Optional[str] = None


def _stream_from_pi_bridge(
    session_id: str,
    prompt: str,
    workspace: Dict[str, Any],
    provider: Optional[str] = None,
):
    """Proxy SSE events from the Node.js Pi / ACP agent bridge."""
    import urllib.request

    url = f"{PI_BRIDGE_URL.rstrip('/')}/agent/stream"
    payload_dict: Dict[str, Any] = {
        "session_id": session_id,
        "prompt": prompt,
        "workspace": workspace,
    }
    if provider:
        payload_dict["provider"] = provider
    payload = json.dumps(payload_dict).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            if SHUTDOWN_EVENT.is_set():
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line.startswith("data: "):
                yield f"{line}\n\n"


@app.post("/api/agent")
async def react_agent_endpoint(req: AgentChatRequest):
    """Autonomous agent streaming loop (Pi/Antigravity ACP bridge primary, NativeAgentHarness fallback)."""
    workspace = req.workspace or {}
    workspace.setdefault("session_id", req.session_id)
    active_provider = (req.provider or os.getenv("VISIONHARNESS_PROVIDER", "pi")).strip().lower()

    def event_generator():
        yield f"data: {json.dumps({'type': 'start'})}\n\n"
        use_bridge = (
            active_provider in ("pi", "antigravity")
            and os.getenv("VISIONHARNESS_USE_PI", "1").lower() not in ("0", "false", "no")
        )
        if use_bridge:
            try:
                for sse_chunk in _stream_from_pi_bridge(
                    req.session_id, req.prompt, workspace, provider=active_provider
                ):
                    if SHUTDOWN_EVENT.is_set():
                        break
                    yield sse_chunk
                return
            except Exception as e:
                if active_provider == "antigravity" or os.getenv("PI_BRIDGE_REQUIRED", "1") in ("1", "true"):
                    yield f"data: {json.dumps({'type': 'error', 'message': f'Agent bridge unreachable ({PI_BRIDGE_URL}): {e}'})}\n\n"
                    yield f"data: {json.dumps({'type': 'done', 'workspace': workspace})}\n\n"
                    return
                print(f"[Agent Bridge Fallback] {e} — falling back to NativeAgentHarness")

        for chunk in HARNESS.stream_turn(
            session_id=req.session_id,
            user_prompt=req.prompt,
            workspace=workspace,
        ):
            if SHUTDOWN_EVENT.is_set():
                break
            yield f"data: {json.dumps(chunk)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/api/components")
def list_components(category: Optional[str] = None, q: Optional[str] = None):
    """List or search verified CV components."""
    return search_components(query=q or "", category=category or "")


@app.post("/api/plan")
async def plan_pipeline(req: PlanRequest):
    """Decompose prompt into a CV workflow spec using Anthropic / MiMo or Antigravity SDK."""
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    try:
        raw_res = await plan_workflow(
            prompt,
            context_has_video=req.context_has_video or False,
            last_video_name=req.last_video_name,
            last_inference_stats=req.last_inference_stats,
        )
        clean_res = raw_res
        spec_obj = None

        if "```json" in clean_res:
            json_str = clean_res.split("```json")[1].split("```")[0].strip()
            try:
                spec_obj = json.loads(json_str)
            except Exception:
                pass
        elif "```" in clean_res:
            json_str = clean_res.split("```")[1].split("```")[0].strip()
            try:
                spec_obj = json.loads(json_str)
            except Exception:
                pass

        diagram_svg = generate_pipeline_svg(spec_obj) if spec_obj else ""
        # Extract conversational text without the raw json block
        conversational_text = raw_res
        if "```json" in conversational_text:
            conversational_text = conversational_text.split("```json")[0].strip()
        elif "```" in conversational_text:
            conversational_text = conversational_text.split("```")[0].strip()

        if not conversational_text:
            conversational_text = "Analysis complete."

        # If user is asking a question about previous stats and no new spec was provided, do not force a new spec
        is_qa_only = bool(req.last_inference_stats and "```" not in raw_res)
        final_spec = None if is_qa_only else spec_obj

        return {"plan_text": conversational_text, "spec": final_spec, "diagram_svg": diagram_svg}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/workflows")
def list_workflows():
    """List all saved workflow specifications."""
    workflows = []
    for f in os.listdir(WORKFLOWS_DIR):
        if f.endswith(".json"):
            p = os.path.join(WORKFLOWS_DIR, f)
            try:
                with open(p, "r", encoding="utf-8") as wf:
                    workflows.append(json.load(wf))
            except Exception:
                pass
    return workflows


@app.post("/api/workflows")
def save_workflow(spec: WorkflowSpec):
    """Save or update a workflow specification."""
    filename = f"{spec.id}.json"
    p = os.path.join(WORKFLOWS_DIR, filename)
    with open(p, "w", encoding="utf-8") as f:
        f.write(spec.model_dump_json(indent=2))
    return {"status": "saved", "path": p, "id": spec.id}


@app.delete("/api/workflows/{workflow_id}")
def delete_workflow(workflow_id: str):
    """Delete a saved workflow specification."""
    safe_id = os.path.basename((workflow_id or "").strip())
    if not safe_id:
        raise HTTPException(status_code=400, detail="Invalid workflow_id.")
    p = os.path.join(WORKFLOWS_DIR, f"{safe_id}.json")
    if not os.path.isfile(p):
        raise HTTPException(status_code=404, detail=f"Workflow '{safe_id}' not found.")
    os.remove(p)
    return {"status": "deleted", "id": safe_id}


@app.post("/api/ground")
async def ground_video_scene(
    workflow_id: str = Form(...),
    prompt: Optional[str] = Form("Track entities in video"),
    video: Optional[UploadFile] = File(None),
    video_path: Optional[str] = Form(None),
):
    """VLM Scene Grounding Endpoint: Inspects sampled footage frames and streams the explanation."""
    target_video = video_path
    if video:
        safe_filename = video.filename.replace(" ", "_") if video.filename else "input.mp4"
        save_name = f"upload_{int(time.time())}_{safe_filename}"
        target_video = os.path.join(UPLOADS_DIR, save_name)
        with open(target_video, "wb") as f_out:
            shutil.copyfileobj(video.file, f_out)

    if not target_video or not os.path.exists(target_video):
        synthetic_path = "./tests/synthetic_test.mp4"
        if os.path.exists(synthetic_path):
            target_video = synthetic_path
        else:
            raise HTTPException(status_code=400, detail="A valid video file or path is required.")

    def event_stream():
        for chunk in stream_ground_scene_with_vlm(target_video, prompt):
            chunk["video_path"] = target_video
            chunk["video_name"] = os.path.basename(target_video)
            yield f"data: {json.dumps(chunk)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/run")
async def run_pipeline(
    workflow_id: str = Form(...),
    spec_json: Optional[str] = Form(None),
    video: Optional[UploadFile] = File(None),
    video_path: Optional[str] = Form(None),
    max_frames: Optional[int] = Form(None),
):
    """Execute a workflow against an uploaded video file or existing path/stream."""
    # Load workflow spec from spec_json or from workflows directory
    spec = None
    if spec_json:
        try:
            spec = WorkflowSpec.model_validate(json.loads(spec_json))
        except Exception:
            pass

    if spec is None:
        spec_path = os.path.join(WORKFLOWS_DIR, f"{workflow_id}.json")
        if os.path.exists(spec_path):
            with open(spec_path, "r", encoding="utf-8") as f:
                spec = WorkflowSpec.model_validate(json.load(f))
        else:
            # Fallback default workflow spec
            spec = WorkflowSpec(
                id=workflow_id,
                name="Auto Vision Pipeline",
                detector=DetectorConfig(model="yolov8n.pt", classes=["car", "person"], confidence=0.35),
                tracker=TrackerConfig(tracker_type="bytetrack"),
                lines=[LineCrossingConfig(name="traffic_line", trigger_in=True, trigger_out=True)]
            )

    # Resolve video source
    target_video = video_path
    if video:
        # Sanitize filename
        safe_filename = video.filename.replace(" ", "_") if video.filename else "input.mp4"
        save_name = f"upload_{int(time.time())}_{safe_filename}"
        target_video = os.path.join(UPLOADS_DIR, save_name)
        with open(target_video, "wb") as f_out:
            shutil.copyfileobj(video.file, f_out)

    if not target_video or not os.path.exists(target_video):
        # Fallback to synthetic test footage if available
        synthetic_path = "./tests/synthetic_test.mp4"
        if os.path.exists(synthetic_path):
            target_video = synthetic_path
        else:
            raise HTTPException(status_code=400, detail="A valid video file or path is required.")

    # Only ground scene if spec does NOT already contain confirmed zones or lines
    scene_analysis_text = None
    geometry_type = None
    has_existing_geometry = bool(spec.zones or spec.lines)
    if not has_existing_geometry:
        try:
            grounding_result = ground_scene_with_vlm(target_video, spec.description or spec.name)
            scene_analysis_text = grounding_result.get("scene_analysis")
            geometry_type = grounding_result.get("geometry_type")

            # Dynamically inject VLM grounded lines or zones
            if geometry_type == "polygon" and grounding_result.get("zones"):
                grounded_zones = []
                for z in grounding_result["zones"]:
                    poly_pts = [Point2D(x=pt["x"], y=pt["y"]) for pt in z.get("polygon", [])]
                    if len(poly_pts) >= 3:
                        grounded_zones.append(ZoneConfig(name=z.get("name", "zone"), polygon=poly_pts))
                if grounded_zones:
                    spec.zones = grounded_zones
                    spec.lines = []  # prioritize polygon zone
            elif grounding_result.get("lines"):
                grounded_lines = []
                for l in grounding_result["lines"]:
                    grounded_lines.append(
                        LineCrossingConfig(
                            name=l.get("name", "line"),
                            start=Point2D(x=l["start"]["x"], y=l["start"]["y"]),
                            end=Point2D(x=l["end"]["x"], y=l["end"]["y"]),
                            trigger_in=l.get("trigger_in", True),
                            trigger_out=l.get("trigger_out", True),
                        )
                    )
                if grounded_lines:
                    spec.lines = grounded_lines
        except Exception as e:
            print(f"[Grounding Warning] Failed to ground scene geometry: {e}")

    # Execute runtime
    output_video_rel = f"output_{spec.id}_{int(time.time())}.mp4"
    output_video_path = os.path.join(OUTPUTS_DIR, output_video_rel)

    source = VideoSource(target_video)
    runtime = VisionRuntime(spec)

    def on_progress(p: Dict[str, Any]):
        p["status"] = "running"
        ACTIVE_PIPELINE_PROGRESS[spec.id] = p

    try:
        stats = runtime.process_video(
            source,
            output_video_path=output_video_path,
            max_frames=max_frames,
            progress_callback=on_progress
        )
    finally:
        ACTIVE_PIPELINE_PROGRESS.pop(spec.id, None)

    stats["video_url"] = f"/output/{output_video_rel}"
    stats["scene_analysis"] = scene_analysis_text
    stats["geometry_type"] = geometry_type

    return stats


# ============================================================================
# Live CCTV Stream Endpoints (Connect, Instant Grounding, Telemetry, MJPEG)
# ============================================================================

class LiveConnectRequest(BaseModel):
    session_id: str
    stream_url: str
    camera_name: Optional[str] = None
    goal: Optional[str] = "Track moving objects and people on live camera"


@app.post("/api/live/connect")
async def connect_live_stream(req: LiveConnectRequest):
    """Verifies live camera stream, captures snapshot, and triggers instant VLM scene grounding."""
    worker = LiveStreamRegistry.get_or_create(req.session_id, req.stream_url)
    if req.camera_name and req.camera_name.strip() and worker.spec:
        worker.spec.name = req.camera_name.strip()
    snapshot = worker.connect_and_capture_snapshot()
    if snapshot is None:
        from visionharness.runtime.camera_discovery import diagnose_stream_error
        raise HTTPException(status_code=400, detail=diagnose_stream_error(req.stream_url))

    # Save snapshot to uploads for VLM inspection and UI thumbnail
    snapshot_rel = f"live_snap_{req.session_id}_{int(time.time())}.jpg"
    snapshot_path = os.path.join(UPLOADS_DIR, snapshot_rel)
    import cv2
    cv2.imwrite(snapshot_path, snapshot, [cv2.IMWRITE_JPEG_QUALITY, 85])

    # Run VLM scene grounding on the captured frame
    grounding_data = {}
    try:
        grounding_data = ground_scene_with_vlm(snapshot_path, req.goal or "Track moving entities")
    except Exception as e:
        print(f"[LiveGrounding Error]: {e}")
        grounding_data = {
            "scene_analysis": "Live CCTV camera connected successfully. Stream is active.",
            "geometry_type": "polygon",
            "zones": [
                {
                    "name": "live_monitoring_zone",
                    "polygon": [{"x": 0.1, "y": 0.2}, {"x": 0.9, "y": 0.2}, {"x": 0.9, "y": 0.9}, {"x": 0.1, "y": 0.9}]
                }
            ]
        }

    # Automatically start worker in background
    worker.start()

    return {
        "status": "connected",
        "session_id": req.session_id,
        "stream_url": req.stream_url,
        "snapshot_url": f"/uploads/{snapshot_rel}",
        "snapshot_path": snapshot_path,
        "grounding": grounding_data,
        "telemetry": worker.get_telemetry()
    }


SHUTDOWN_EVENT = asyncio.Event()


@app.get("/api/live/{session_id}/feed")
async def live_mjpeg_feed(session_id: str, request: Request):
    """Streams live MJPEG frames with graceful disconnect and shutdown handling."""
    worker = LiveStreamRegistry.get(session_id)
    if not worker:
        raise HTTPException(status_code=404, detail="Live stream not found or not active.")

    async def frame_generator():
        last_jpeg = None
        while worker.is_running and not SHUTDOWN_EVENT.is_set():
            if await request.is_disconnected():
                break
            jpeg = worker.get_latest_jpeg()
            if jpeg and jpeg is not last_jpeg:
                last_jpeg = jpeg
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                await asyncio.sleep(0)
            else:
                await asyncio.sleep(0.005)

    return StreamingResponse(frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/live/streams")
def list_live_streams():
    """Return telemetry, health status, and active rule counts for all live cameras (Multi-Cam Wall)."""
    from visionharness.runtime.model_pool import ModelPool

    return {
        "streams": LiveStreamRegistry.list_all(),
        "model_pool": ModelPool.stats(),
    }


@app.get("/api/live/{session_id}/telemetry")
def get_live_telemetry(session_id: str):
    """Pollable endpoint for real-time stream telemetry (FPS, footfall, tracks, occupancy)."""
    worker = LiveStreamRegistry.get(session_id)
    if not worker:
        return {"status": "offline", "fps": 0, "active_tracks": 0, "total_entered": 0, "current_inside": 0}
    return worker.get_telemetry()


class LivePreviewOverlayRequest(BaseModel):
    mode: PreviewOverlayMode


@app.post("/api/live/{session_id}/preview-overlays")
def update_live_preview_overlays(session_id: str, request: LivePreviewOverlayRequest):
    worker = LiveStreamRegistry.get(session_id)
    if not worker:
        raise HTTPException(status_code=404, detail="Live stream not found.")
    worker.preview_overlay_mode = request.mode
    return {"mode": request.mode}


@app.post("/api/live/{session_id}/preview-sync")
def update_live_preview_sync(session_id: str, enabled: bool):
    worker = LiveStreamRegistry.get(session_id)
    if not worker:
        raise HTTPException(status_code=404, detail="Live stream not found.")
    worker.set_preview_sync(enabled)
    return {"enabled": enabled}


@app.post("/api/live/{session_id}/update-spec")
def update_live_spec(session_id: str, spec: WorkflowSpec):
    """Updates live tracking zones/lines and parameters on the active stream."""
    worker = LiveStreamRegistry.get(session_id)
    if worker:
        worker.update_spec(spec)
        return {"status": "updated"}
    return {"status": "not_found"}


@app.get("/api/live/{session_id}/workflows")
def get_live_workflows(session_id: str):
    """Return armed rules, saved drafts, detector info, and recent traces for the visual workflow canvas."""
    from visionharness.core.workflow_runs import list_drafts, list_runs

    worker = LiveStreamRegistry.get(session_id)
    rules = worker.list_alert_rules() if worker else []
    detector = (
        {
            "model": worker.spec.detector.model,
            "classes": list(worker.spec.detector.classes or []),
            "confidence": worker.spec.detector.confidence,
        }
        if worker and worker.spec and worker.spec.detector
        else None
    )
    zones = [z.name for z in (worker.spec.zones or [])] if worker and worker.spec else []
    lines = [l.name for l in (worker.spec.lines or [])] if worker and worker.spec else []
    drafts = list_drafts(session_id, limit=20)
    runs = list_runs(session_id, rule_id=None, limit=30)
    return {
        "session_id": session_id,
        "stream_online": bool(worker and worker.is_connected),
        "detector": detector,
        "zones": zones,
        "lines": lines,
        "rules": rules,
        "drafts": drafts,
        "runs": runs,
    }


@app.post("/api/live/{session_id}/workflows/arm")
def arm_live_workflow(session_id: str, payload: Dict[str, Any]):
    """Promote a saved draft (by draft_id) to an armed live rule using the existing validation path."""
    from visionharness.agent.tools import _set_alert_rule

    draft_id = payload.get("draft_id")
    if not draft_id:
        raise HTTPException(status_code=400, detail="draft_id is required")
    result = _set_alert_rule(
        {"action": "add", "draft_id": draft_id, "session_id": session_id},
        {"session_id": session_id},
    )
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return result


@app.delete("/api/live/{session_id}/workflows/rules/{rule_id}")
def delete_live_workflow_rule(session_id: str, rule_id: str):
    """Remove an armed live alert rule."""
    worker = LiveStreamRegistry.get(session_id)
    if not worker:
        raise HTTPException(status_code=404, detail="Live stream not found.")
    removed = worker.remove_alert_rule(rule_id)
    return {"status": "removed" if removed else "not_found", "rule_id": rule_id}


@app.delete("/api/live/{session_id}/workflows/drafts/{draft_id}")
def delete_live_workflow_draft(session_id: str, draft_id: str):
    """Delete a saved workflow draft."""
    from visionharness.core.workflow_runs import delete_draft

    removed = delete_draft(session_id, draft_id)
    return {"status": "removed" if removed else "not_found", "draft_id": draft_id}


@app.post("/api/live/{session_id}/push-frame")
async def push_live_frame(session_id: str, request: Request):
    """Ingests a JPEG frame pushed from browser tab/screen capture."""
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="Empty frame payload")
    worker = LiveStreamRegistry.get(session_id)
    if not worker or not worker.is_running:
        worker = LiveStreamRegistry.get_or_create(session_id, "push")
        worker.start()
    ok = worker.push_frame_bytes(body)
    if not ok:
        raise HTTPException(status_code=400, detail="Invalid JPEG frame")
    return {"status": "ok"}


@app.on_event("shutdown")
def _shutdown_live_streams():
    """Signal SSE/MJPEG generators to exit, abort active agent turns, and stop all live camera workers cleanly."""
    SHUTDOWN_EVENT.set()
    try:
        HARNESS.abort_all()
    except Exception:
        pass
    for sid in list(LiveStreamRegistry._streams.keys()):
        LiveStreamRegistry.stop(sid)


@app.on_event("startup")
def _install_signal_fast_shutdown():
    """Ensure Ctrl+C / SIGTERM sets SHUTDOWN_EVENT immediately before uvicorn waits on open MJPEG/SSE streams."""
    import signal

    def _wrap_sig(sig):
        prev = signal.getsignal(sig)

        def _handler(signum, frame):
            try:
                SHUTDOWN_EVENT.set()
                HARNESS.abort_all()
                for sid in list(LiveStreamRegistry._streams.keys()):
                    LiveStreamRegistry.stop(sid)
            except Exception:
                pass
            if callable(prev):
                prev(signum, frame)

        try:
            signal.signal(sig, _handler)
        except Exception:
            pass

    for s in (signal.SIGINT, signal.SIGTERM):
        _wrap_sig(s)


@app.on_event("startup")
def _resume_saved_live_streams():
    """Auto-resume persisted CCTV streams and all concurrent alert rules on server boot."""
    saved = load_all_live_states()
    for sid, cfg in saved.items():
        url = cfg.get("stream_url")
        if not url or url == "push":
            continue
        try:
            restored_spec = None
            if isinstance(cfg.get("spec"), dict):
                try:
                    restored_spec = WorkflowSpec.model_validate(cfg["spec"])
                except Exception as se:
                    print(f"[AutoResume] Spec restore warning for {sid}: {se}")
            worker = LiveStreamRegistry.get_or_create(sid, url, spec=restored_spec)
            rules_list = cfg.get("alert_rules")
            if not rules_list and cfg.get("alert_rule"):
                rules_list = [cfg["alert_rule"]]
            for idx_r, rule in enumerate(rules_list or []):
                if rule and rule.get("classes"):
                    worker.set_alert_rule(
                        classes=rule["classes"],
                        cooldown_sec=rule.get("cooldown_sec", 10.0),
                        label=rule.get("label", ""),
                        min_confidence=rule.get("min_confidence", 0.55),
                        min_consecutive_frames=rule.get("min_consecutive_frames", 3),
                        min_duration_sec=rule.get("min_duration_sec", 0.0),
                        max_alerts=rule.get("max_alerts"),
                        zone_only=bool(rule.get("zone_only", False)),
                        zone_name=rule.get("zone_name"),
                        line_trigger=rule.get("line_trigger"),
                        min_count=int(rule.get("min_count") or 1),
                        alert_on_absence=bool(rule.get("alert_on_absence", False)),
                        active_hours=rule.get("active_hours"),
                        verify_prompt=rule.get("verify_prompt"),
                        record_clip=bool(rule.get("record_clip", True)),
                        unique_tracks_only=bool(rule.get("unique_tracks_only", False)),
                        require_overlap_class=rule.get("require_overlap_class"),
                        missing_overlap_class=rule.get("missing_overlap_class"),
                        read_text=bool(rule.get("read_text", False)),
                        ocr_exclude=rule.get("ocr_exclude"),
                        ocr_include=rule.get("ocr_include"),
                        horizontal_only=bool(rule.get("horizontal_only", False)),
                        reference_id=rule.get("reference_id"),
                        reference_threshold=rule.get("reference_threshold"),
                        pipeline=rule.get("pipeline"),
                        per_track=bool(rule.get("per_track", False)),
                        notify=bool(rule.get("notify", True)),
                        append=(idx_r > 0),
                        rule_id=rule.get("rule_id"),
                    )
            worker.start()
        except Exception as e:
            print(f"[AutoResume] Failed to resume {sid}: {e}")


@app.post("/api/live/{session_id}/stop")
def stop_live_stream(session_id: str):
    """Stops the live camera ingestion worker and clears persisted auto-resume state."""
    LiveStreamRegistry.stop(session_id)
    remove_live_stream_state(session_id)
    return {"status": "stopped"}


# ============================================================================
# Real-Time Detection Alerts Endpoints
# ============================================================================

@app.get("/api/alerts")
def get_alerts(session_id: Optional[str] = None, object_class: Optional[str] = None, limit: int = 100):
    """List logged real-time detection alerts (newest first) with optional filters."""
    return {"alerts": list_alerts(session_id=session_id, object_class=object_class, limit=limit)}


@app.delete("/api/alerts")
def delete_alerts(session_id: Optional[str] = None):
    """Clear logged alerts (all or for a specific stream session)."""
    removed = clear_alerts(session_id=session_id)
    return {"status": "cleared", "removed": removed}


@app.get("/api/nvr/segments")
def get_nvr_segments(session_id: Optional[str] = None, limit: int = 60):
    """List recorded rolling 24/7 NVR MP4 segments."""
    from visionharness.runtime.nvr_recorder import list_nvr_segments

    return {"segments": list_nvr_segments(session_id=session_id, limit=limit)}


@app.post("/api/nvr/{session_id}/toggle")
def toggle_nvr_recording(session_id: str, enabled: bool = True):
    """Enable or disable rolling 24/7 NVR recording on an active live stream."""
    worker = LiveStreamRegistry.get(session_id)
    if not worker:
        raise HTTPException(status_code=404, detail="Live stream not found.")
    state = worker.set_nvr_enabled(enabled)
    return {"status": "ok", "session_id": session_id, "nvr_enabled": state}


class LivePerfConfigRequest(BaseModel):
    detect_stride: Optional[int] = None
    imgsz: Optional[int] = None


@app.post("/api/live/{session_id}/perf")
def update_live_perf_config(session_id: str, req: LivePerfConfigRequest):
    """Live-tune detection stride (1-8) and inference resolution (imgsz) without reconnecting."""
    worker = LiveStreamRegistry.get(session_id)
    if not worker:
        raise HTTPException(status_code=404, detail="Live stream not found.")
    try:
        perf = worker.set_perf_config(detect_stride=req.detect_stride, imgsz=req.imgsz)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"status": "ok", "session_id": session_id, **perf}


class LiveWidgetsRequest(BaseModel):
    cards: List[Dict[str, Any]] = []


@app.post("/api/live/{session_id}/widgets")
def update_live_widgets(session_id: str, req: LiveWidgetsRequest):
    """Pin custom telemetry/status cards below the live CCTV stream canvas."""
    worker = LiveStreamRegistry.get(session_id)
    if not worker:
        raise HTTPException(status_code=404, detail="Live stream not found.")
    saved = worker.set_dashboard_cards(req.cards)
    return {"status": "ok", "session_id": session_id, "cards": saved}


@app.post("/api/ocr/read")
async def ocr_read_image(file: UploadFile = File(...), min_conf: float = 0.45):
    """Run lightweight RapidOCR on an uploaded image/crop (e.g. license plate, sign, receipt)."""
    import cv2
    import numpy as np
    from visionharness.runtime.ocr_reader import is_ocr_available, read_text

    if not is_ocr_available():
        raise HTTPException(
            status_code=503,
            detail="OCR engine not installed. Run: pip install rapidocr-onnxruntime",
        )
    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode uploaded image.")
    res = read_text(img, min_conf=min_conf)
    return {"status": "ok", **res}


@app.post("/api/references/upload")
async def upload_reference_image(
    file: UploadFile = File(...),
    name: str = Form("Target"),
    mode: str = Form("appearance"),
    classes: str = Form("person"),
):
    """Upload a reference photo (face or appearance) for 'Find This' live matching."""
    from visionharness.runtime.reference_matcher import save_reference

    raw = await file.read()
    cls_list = [c.strip().lower() for c in classes.split(",") if c.strip()]
    try:
        meta = save_reference(name=name, image_bytes=raw, mode=mode, classes=cls_list)
        return {"status": "ok", "reference": meta}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/references")
def get_references():
    """List saved visual reference photos."""
    from visionharness.runtime.reference_matcher import list_references

    return {"references": list_references()}


@app.delete("/api/references/{ref_id}")
def remove_reference(ref_id: str):
    """Delete a saved visual reference photo."""
    from visionharness.runtime.reference_matcher import delete_reference

    ok = delete_reference(ref_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Reference '{ref_id}' not found.")
    return {"status": "deleted", "ref_id": ref_id}


class RoboflowConfigRequest(BaseModel):
    api_key: str = ""


@app.get("/api/roboflow/config")
def get_roboflow_config():
    """Return masked Roboflow Private API Key status."""
    from visionharness.runtime.roboflow_hub import get_roboflow_api_key

    key = get_roboflow_api_key()
    masked = f"{key[:4]}...{key[-4:]}" if len(key) > 8 else ("configured" if key else "")
    return {"configured": bool(key), "masked_key": masked}


@app.post("/api/roboflow/config")
def save_roboflow_config(req: RoboflowConfigRequest):
    """Save ROBOFLOW_API_KEY to .env and process environment."""
    from visionharness.runtime.roboflow_hub import set_roboflow_api_key

    saved = set_roboflow_api_key(req.api_key)
    return {"status": "ok", "configured": bool(saved)}


@app.get("/api/roboflow/search")
def search_roboflow_endpoint(q: str, limit: int = 8):
    """Search Roboflow Universe projects."""
    from visionharness.runtime.roboflow_hub import search_roboflow_models

    return {"results": search_roboflow_models(q, limit=limit)}


class NotificationConfigRequest(BaseModel):
    telegram_bot_token: Optional[str] = None
    telegram_chat_id: Optional[str] = None
    discord_webhook_url: Optional[str] = None
    webhook_url: Optional[str] = None


@app.get("/api/notifications/config")
def get_notifications_config():
    """Return configured notification channels (Telegram, Discord, Webhook)."""
    from visionharness.runtime.notifier import get_notification_config

    return get_notification_config()


@app.post("/api/notifications/config")
def save_notifications_config(cfg: NotificationConfigRequest):
    """Persist Telegram / Discord / Webhook notification credentials to .env."""
    updates: Dict[str, str] = {}
    if cfg.telegram_bot_token is not None and cfg.telegram_bot_token.strip():
        updates["TELEGRAM_BOT_TOKEN"] = cfg.telegram_bot_token.strip()
    if cfg.telegram_chat_id is not None and cfg.telegram_chat_id.strip():
        updates["TELEGRAM_CHAT_ID"] = cfg.telegram_chat_id.strip()
    if cfg.discord_webhook_url is not None and cfg.discord_webhook_url.strip():
        updates["DISCORD_WEBHOOK_URL"] = cfg.discord_webhook_url.strip()
    if cfg.webhook_url is not None and cfg.webhook_url.strip():
        updates["VISIONHARNESS_WEBHOOK_URL"] = cfg.webhook_url.strip()
    _upsert_env_keys(updates)
    from visionharness.runtime.notifier import get_notification_config

    return {"status": "saved", "channels": get_notification_config()}


# =========================================================================
# Local & Popular Models Library (Inventory, RAM/Disk Macros, Download, Delete)
# =========================================================================

POPULAR_MODELS_CATALOG = [
    {
        "id": "yolo11n.pt",
        "name": "YOLO11 Nano",
        "family": "YOLO11",
        "tier": "n",
        "est_disk_mb": 5.4,
        "est_ram_mb": 180,
        "description": "Fastest general-purpose detector. Ideal for real-time CPU or multi-camera CCTV.",
        "tags": ["fast", "80 COCO", "default"],
    },
    {
        "id": "yolo11s.pt",
        "name": "YOLO11 Small",
        "family": "YOLO11",
        "tier": "s",
        "est_disk_mb": 18.5,
        "est_ram_mb": 280,
        "description": "Higher recall on small/distant CCTV subjects while staying responsive.",
        "tags": ["balanced", "small objects"],
    },
    {
        "id": "yolo11m.pt",
        "name": "YOLO11 Medium",
        "family": "YOLO11",
        "tier": "m",
        "est_disk_mb": 38.8,
        "est_ram_mb": 460,
        "description": "High-accuracy detector for dense crowds, GPU deployments, and occlusion.",
        "tags": ["high accuracy", "GPU"],
    },
    {
        "id": "yolov8n.pt",
        "name": "YOLOv8 Nano",
        "family": "YOLOv8",
        "tier": "n",
        "est_disk_mb": 6.2,
        "est_ram_mb": 180,
        "description": "Battle-tested lightweight detector for edge devices and CPU streams.",
        "tags": ["fast", "edge"],
    },
    {
        "id": "yolov8s.pt",
        "name": "YOLOv8 Small",
        "family": "YOLOv8",
        "tier": "s",
        "est_disk_mb": 21.5,
        "est_ram_mb": 290,
        "description": "Solid step up in precision over Nano for retail and perimeter feeds.",
        "tags": ["balanced", "80 COCO"],
    },
    {
        "id": "yolov8s-worldv2.pt",
        "name": "YOLO-World v2 Small",
        "family": "YOLO-World",
        "tier": "s",
        "est_disk_mb": 27.0,
        "est_ram_mb": 420,
        "description": "Open-vocabulary detector: type any custom class (hard hat, forklift, package).",
        "tags": ["open-vocab", "custom classes"],
    },
    {
        "id": "yolo11n-pose.pt",
        "name": "YOLO11 Nano Pose",
        "family": "YOLO11 Pose",
        "tier": "n",
        "est_disk_mb": 6.0,
        "est_ram_mb": 200,
        "description": "Detects 17 human body keypoints in real time for fall/posture analytics.",
        "tags": ["pose", "keypoints"],
    },
    {
        "id": "yolo11n-seg.pt",
        "name": "YOLO11 Nano Seg",
        "family": "YOLO11 Seg",
        "tier": "n",
        "est_disk_mb": 5.9,
        "est_ram_mb": 210,
        "description": "Pixel-level instance segmentation masks at real-time nano speed.",
        "tags": ["segmentation", "masks"],
    },
]

_CATALOG_BY_ID = {m["id"].lower(): m for m in POPULAR_MODELS_CATALOG}


def _estimate_ram_mb(filename: str, disk_mb: float) -> int:
    meta = _CATALOG_BY_ID.get(os.path.basename(filename).lower())
    if meta:
        return int(meta["est_ram_mb"])
    return int(max(160, round(disk_mb * 10 + 120)))


def _scan_downloaded_models() -> List[Dict[str, Any]]:
    from visionharness.runtime.model_pool import ModelPool
    from visionharness.runtime.system_compat import MODELS_CACHE_DIR, _detect_model_tier

    loaded_names = {os.path.basename(str(n)).lower() for n in ModelPool.stats().get("loaded_models", [])}
    seen_paths = set()
    items: List[Dict[str, Any]] = []

    search_dirs = []
    if os.path.isdir(MODELS_CACHE_DIR):
        search_dirs.append(("cache", MODELS_CACHE_DIR))
    cwd = os.getcwd()
    if os.path.abspath(cwd) != os.path.abspath(MODELS_CACHE_DIR):
        search_dirs.append(("workspace", cwd))

    for location, d in search_dirs:
        try:
            fnames = sorted(os.listdir(d))
        except Exception:
            continue
        for fname in fnames:
            if not fname.lower().endswith((".pt", ".onnx")):
                continue
            full = os.path.abspath(os.path.join(d, fname))
            if not os.path.isfile(full) or full.lower() in seen_paths:
                continue
            seen_paths.add(full.lower())
            size_mb = round(os.path.getsize(full) / (1024 * 1024), 2)
            cat = _CATALOG_BY_ID.get(fname.lower())
            is_loaded = fname.lower() in loaded_names
            items.append(
                {
                    "id": fname,
                    "name": cat["name"] if cat else fname,
                    "family": cat["family"] if cat else "Custom",
                    "tier": cat["tier"] if cat else (_detect_model_tier(fname) or "custom"),
                    "description": cat["description"] if cat else f"Local {location} weight file",
                    "tags": cat["tags"] if cat else [location, os.path.splitext(fname)[1].lstrip(".").upper()],
                    "local_path": full,
                    "location": location,
                    "disk_mb": size_mb,
                    "est_ram_mb": _estimate_ram_mb(fname, size_mb),
                    "loaded_in_memory": is_loaded,
                }
            )
    return items


@app.get("/api/models")
def list_models_inventory():
    """Return downloaded models, popular downloadable models, and system disk/RAM macros."""
    from visionharness.runtime.system_compat import (
        MODELS_CACHE_DIR,
        check_model_compatibility,
        get_system_profile,
    )

    profile = get_system_profile(MODELS_CACHE_DIR)
    downloaded = _scan_downloaded_models()
    downloaded_ids = {m["id"].lower() for m in downloaded}

    popular = []
    for entry in POPULAR_MODELS_CATALOG:
        if entry["id"].lower() in downloaded_ids:
            continue
        compat = check_model_compatibility(
            filename=entry["id"],
            size_mb=entry["est_disk_mb"],
            mode="ultralytics",
            profile=profile,
        )
        popular.append(
            {
                **entry,
                "compatible": compat["compatible"],
                "compat_level": compat["level"],
                "compat_warnings": compat["warnings"],
            }
        )

    from visionharness.runtime.model_hub import get_download_status

    total_disk_mb = round(sum(m["disk_mb"] for m in downloaded), 2)
    loaded_ram_mb = sum(m["est_ram_mb"] for m in downloaded if m["loaded_in_memory"])

    return {
        "downloaded": downloaded,
        "popular": popular,
        "downloading": get_download_status(),
        "macros": {
            "downloaded_count": len(downloaded),
            "loaded_count": sum(1 for m in downloaded if m["loaded_in_memory"]),
            "total_disk_mb": total_disk_mb,
            "loaded_ram_mb": loaded_ram_mb,
            "disk_free_gb": profile.get("disk_free_gb"),
            "ram_total_gb": profile.get("ram_total_gb"),
            "ram_available_gb": profile.get("ram_available_gb"),
            "vram_total_gb": profile.get("vram_total_gb"),
            "vram_free_gb": profile.get("vram_free_gb"),
            "device": profile.get("device"),
            "device_name": profile.get("device_name"),
        },
    }


class ModelDownloadRequest(BaseModel):
    model: str
    repo_id: Optional[str] = None
    filename: Optional[str] = None


@app.post("/api/models/download")
def download_model_endpoint(req: ModelDownloadRequest):
    """Download a popular Ultralytics model (or Hugging Face weight) into models_cache."""
    from visionharness.runtime.model_hub import download_ultralytics_model

    if req.repo_id:
        from visionharness.runtime.model_hub import download_hf_model
        return download_hf_model(repo_id=req.repo_id, filename=req.filename)

    res = download_ultralytics_model(req.model)
    if res.get("status") == "error":
        code = 400 if "Invalid" in str(res.get("error")) else 500
        raise HTTPException(status_code=code, detail=res.get("error"))
    return res


@app.delete("/api/models/{model_id}")
def delete_model_endpoint(model_id: str):
    """Unload a model from ModelPool and delete its weight file from disk."""
    from visionharness.runtime.model_pool import ModelPool
    from visionharness.runtime.system_compat import MODELS_CACHE_DIR

    safe_name = os.path.basename((model_id or "").strip())
    if not safe_name or not safe_name.lower().endswith((".pt", ".onnx")):
        raise HTTPException(status_code=400, detail="Invalid model filename.")

    candidates = [
        os.path.join(MODELS_CACHE_DIR, safe_name),
        os.path.join(os.getcwd(), safe_name),
    ]
    deleted_paths = []
    freed_mb = 0.0

    # Release any in-memory pooled tensors first
    ModelPool.unload(safe_name)

    for path in candidates:
        abs_p = os.path.abspath(path)
        if os.path.isfile(abs_p):
            freed_mb += os.path.getsize(abs_p) / (1024 * 1024)
            os.remove(abs_p)
            deleted_paths.append(abs_p)

    if not deleted_paths:
        raise HTTPException(status_code=404, detail=f"Model '{safe_name}' not found on disk.")

    return {
        "status": "deleted",
        "model": safe_name,
        "freed_mb": round(freed_mb, 2),
        "deleted_paths": deleted_paths,
    }


_WEB_OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "web", "out"))
if os.path.isdir(_WEB_OUT_DIR):
    app.mount("/", StaticFiles(directory=_WEB_OUT_DIR, html=True), name="web_ui")



