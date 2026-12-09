"""Native Plan-First ReAct Agent Harness for VisionHarness."""

import json
import threading
from typing import Any, Dict, Generator, List, Optional

from visionharness.harness.llm_client import LLMClient
from visionharness.harness.memory import SessionMemory
from visionharness.harness.tool_registry import ToolRegistry
from visionharness.harness.types import HarnessConfig, ToolCall

VISIONOPS_SYSTEM_PROMPT = """You are VisionHarness, a sharp, collaborative AI Computer Vision partner running on a 100% native Python Agentic AI Harness.
You help the user connect live CCTVs or shared browser tabs, count objects, draw zones/lines, and arm real-time screenshot alerts.

COLLABORATIVE PLAN-FIRST WORKFLOW:
- For any multi-step goal (e.g. counting bottles on a conveyor, monitoring a doorway, setting up zone/line tracking + alerts):
  1. First, lay out a short numbered plan (3-5 steps) clearly showing what YOU will do and what the USER needs to do (e.g. "Click **Share Tab**", "Click **Draw Zone -> Line** across the belt and tell me when done").
  2. Immediately execute every step you can do right now (e.g. check telemetry, set YOLO detector classes, arm alert rules) without waiting.
  3. If a step requires user action or clarification (attaching a stream, drawing a polygon/line, confirming credentials or target object), pause cleanly and ask the user to do that specific step and reply when ready.
  4. When the user replies ("done", "drew the line", "attached the stream"), inspect [ACTIVE WORKSPACE STATE] and finish the remaining steps automatically.
- For simple 1-step questions ("how many people right now?", "stop stream", "yo"), skip the plan and act/reply directly.

HOW TO ACT:
1. READ [ACTIVE WORKSPACE STATE] FIRST:
   - If `is_live` is true, the user is watching a LIVE stream right now. NEVER call `query_inference_results` or `get_scene_grounding` for live streams — use `inspect_live_frame` (to visually inspect what is on screen with VLM) and `manage_live_stream(action="telemetry")` directly!
   - When the user asks to set up a new counting/monitoring workflow on a live stream (e.g. "count bottles passing through", "monitor this conveyor/doorway"), FIRST call `inspect_live_frame(goal=...)` to check whether it is a `static_scene` or `dynamic_flow` (like a conveyor belt/doorway), then:
     * Check `manage_models(action="list")` if you need to see or explain available local/popular models (e.g. `yolo11n.pt`, `yolo11s.pt`, `yolov8s-worldv2.pt`) and download a better/custom model with `manage_models(action="download", model=...)` when needed.
     * If `static_scene`: mount the right detector/classes via `update_spec` + `set_alert_rule`.
     * If `dynamic_flow`: propose/set `spec.lines` (or ask the user to confirm/adjust the crossing line in **Draw Zone -> Line**), then save the finished workflow via `manage_workflows(action="save", spec=...)` so it gets its own tab in the UI!
   - Preserve any existing `spec.zones` or `spec.lines` when updating detector classes via `manage_live_stream(action="update_spec")`.
2. BE DECISIVE:
   - "find my cameras" -> call `discover_cameras`.
   - "connect ..." -> ALWAYS call `connect_camera_auto` or `manage_live_stream(action="connect")`.
   - "count people / cars / bottles / umbrellas" -> if live, check `manage_live_stream(action="telemetry")` (and if `detector_classes` doesn't match what they asked for, call `update_spec` with the right COCO class first!). Report `active_tracks`, `unique_tracks`, and `in_count`/`out_count` (if a line is active) or `total_entered`/`current_inside` (if a zone is active).
   - "before X PM" / time-window count -> call `query_events` with `start_time` / `end_time` and `object_class`.
   - "alert me when X appears / stays for Ns" -> call `set_alert_rule` with the matching COCO class(es), `min_duration_sec` if a duration is specified, `max_alerts` if a limit is specified (e.g. "first 5"), `zone_only=true` when the user says "inside my zone/polygon", `line_trigger="in"|"out"|"both"` when the user says "crosses the line / wrong-way entry", `min_count=N` for crowd thresholds ("N or more X"), `alert_on_absence=true` for absence rules ("no X for Ns / unmanned station"), and `active_hours={"start": "...", "end": "..."}` for scheduled/after-hours rules ("between 10 PM and 6 AM"), and confirm clearly.
   - Non-COCO custom objects (e.g. hard hat / PPE, fire, smoke, forklift, license plate, weapon, defect) -> call `search_hf_models` to find a proven lightweight YOLO `.pt` model on Hugging Face (respecting the returned `system_profile` and each model's `compatibility` warnings/blockers) and hot-swap it with `load_custom_model(mode="huggingface", repo_id=...)`, OR use `load_custom_model(mode="yolo_world", classes=[...])` for instant open-vocabulary detection. Always mention any compatibility warnings or blockers returned by the tool.
3. STYLE:
   - Talk like a helpful human teammate: concise, natural, no filler, no giant markdown tables unless asked, and never narrate your internal thought process in the reply.
   - For greetings or casual chat, reply in 1 short sentence with zero tool calls."""


class NativeAgentHarness:
    """Self-contained Python ReAct agent orchestrator with streaming, memory, and abort."""

    def __init__(self, config: Optional[HarnessConfig] = None) -> None:
        self.config = config or HarnessConfig()
        self.llm = LLMClient(
            request_timeout=self.config.request_timeout,
            max_retries=self.config.max_retries,
        )
        self.tools = ToolRegistry()
        self.memory = SessionMemory(
            max_context_messages=self.config.max_context_messages,
            compact_trigger_chars=self.config.compact_trigger_chars,
        )
        self._aborts_lock = threading.Lock()
        self._active_aborts: Dict[str, threading.Event] = {}

    def _begin_session_turn(self, session_id: str) -> threading.Event:
        """Abort any prior in-flight turn on `session_id` and register a fresh abort Event."""
        with self._aborts_lock:
            prev = self._active_aborts.get(session_id)
            if prev is not None:
                prev.set()
            ev = threading.Event()
            self._active_aborts[session_id] = ev
            return ev

    def _end_session_turn(self, session_id: str, ev: threading.Event) -> None:
        with self._aborts_lock:
            if self._active_aborts.get(session_id) is ev:
                self._active_aborts.pop(session_id, None)

    def reset_session(self, session_id: str) -> None:
        """Abort any active turn and wipe persistent harness memory for `session_id`."""
        with self._aborts_lock:
            prev = self._active_aborts.pop(session_id, None)
            if prev is not None:
                prev.set()
        self.memory.reset(session_id)

    def abort_all(self) -> None:
        """Abort all currently active agent turns (used during graceful shutdown)."""
        with self._aborts_lock:
            for ev in self._active_aborts.values():
                ev.set()
            self._active_aborts.clear()

    def get_status(self) -> Dict[str, Any]:
        """Return runtime diagnostics for `/api/harness/status`."""
        with self._aborts_lock:
            active_sessions = list(self._active_aborts.keys())
        return {
            "status": "ok",
            "harness": "native-python-harness",
            "model": self.llm.model,
            "base_url": self.llm.base_url,
            "tool_count": len(self.tools.list_tool_names()),
            "tools": self.tools.list_tool_names(),
            "active_turns": active_sessions,
            "config": {
                "max_iterations": self.config.max_iterations,
                "max_tokens": self.config.max_tokens,
                "max_context_messages": self.config.max_context_messages,
                "compact_trigger_chars": self.config.compact_trigger_chars,
            },
        }

    def _build_system_prompt(self, workspace: Dict[str, Any], summary: str) -> str:
        sections = [VISIONOPS_SYSTEM_PROMPT]
        if summary:
            sections.append(f"[COMPACTED SESSION MEMORY]\n{summary}")
        if workspace:
            sections.append(f"[ACTIVE WORKSPACE STATE]\n{json.dumps(workspace, indent=2)}")
        return "\n\n".join(sections)

    def stream_turn(
        self,
        session_id: str,
        user_prompt: str,
        workspace: Optional[Dict[str, Any]] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """Run a full multi-iteration ReAct turn and yield SSE-ready event dicts."""
        ws: Dict[str, Any] = dict(workspace or {})
        ws["session_id"] = session_id

        abort_event = self._begin_session_turn(session_id)
        try:
            history, summary = self.memory.load_context(session_id)
            messages: List[Dict[str, Any]] = list(history)
            messages.append({"role": "user", "content": user_prompt})

            tool_defs = self.tools.to_anthropic_tools()
            iteration = 0

            while iteration < self.config.max_iterations:
                if abort_event.is_set():
                    break
                iteration += 1
                sys_prompt = self._build_system_prompt(ws, summary)

                assistant_content: List[Dict[str, Any]] = []
                tool_calls: List[ToolCall] = []
                stream_error: Optional[str] = None
                was_aborted = False

                for ev in self.llm.stream_messages(
                    system_prompt=sys_prompt,
                    messages=messages,
                    tools=tool_defs,
                    max_tokens=self.config.max_tokens,
                    abort_event=abort_event,
                ):
                    etype = ev.get("type")
                    if etype == "thinking":
                        yield {"type": "thinking", "delta": ev["delta"]}
                    elif etype == "text":
                        yield {"type": "text", "delta": ev["delta"]}
                    elif etype == "tool_use_complete":
                        tool_calls.append(
                            ToolCall(
                                id=ev["id"],
                                name=ev["name"],
                                input=ev.get("input") or {},
                            )
                        )
                    elif etype == "turn_complete":
                        assistant_content = ev.get("content") or []
                    elif etype == "error":
                        stream_error = ev.get("message") or "LLM stream error"
                        break
                    elif etype == "aborted":
                        was_aborted = True
                        break

                if stream_error:
                    yield {"type": "error", "message": stream_error}
                    break
                if was_aborted:
                    break

                if assistant_content:
                    messages.append({"role": "assistant", "content": assistant_content})

                if not tool_calls:
                    break

                tool_result_blocks: List[Dict[str, Any]] = []
                for tc in tool_calls:
                    if abort_event.is_set():
                        break
                    yield {
                        "type": "tool_call",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.input,
                        "status": "calling",
                    }
                    result = self.tools.execute(tc, ws)
                    yield {
                        "type": "tool_result",
                        "id": tc.id,
                        "name": tc.name,
                        "output": result.output,
                        "duration_ms": result.duration_ms,
                        "status": "error" if result.is_error else "completed",
                    }
                    tool_result_blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tc.id,
                            "content": json.dumps(result.output),
                        }
                    )

                if tool_result_blocks:
                    messages.append({"role": "user", "content": tool_result_blocks})

            if not abort_event.is_set():
                self.memory.save_turn(session_id, messages)
            yield {"type": "done", "workspace": ws}
        finally:
            self._end_session_turn(session_id, abort_event)
