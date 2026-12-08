"""Persistent multi-turn session memory with automatic context compaction."""

import json
import os
import threading
import time
from typing import Any, Dict, List, Tuple

from visionharness.core.session_store import SessionStore

DATA_DIR = os.getenv("VISIONHARNESS_DATA_DIR", ".")
SESSIONS_DIR = os.getenv("VISIONHARNESS_SESSIONS_DIR", os.path.join(DATA_DIR, "sessions"))


def _content_to_text(content: Any) -> str:
    """Extract a concise readable representation from Anthropic content blocks or strings."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return json.dumps(content)
    parts: List[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text" and block.get("text"):
            parts.append(block["text"])
        elif btype == "tool_use":
            parts.append(f"[tool_call {block.get('name')}({json.dumps(block.get('input') or {})})]")
        elif btype == "tool_result":
            raw = str(block.get("content") or "")
            parts.append(f"[tool_result {raw[:240]}]")
    return " ".join(parts).strip()


class SessionMemory:
    """Manages per-session harness message transcripts, hydration, and compaction."""

    def __init__(self, max_context_messages: int = 24, compact_trigger_chars: int = 24000) -> None:
        self.max_context_messages = max_context_messages
        self.compact_trigger_chars = compact_trigger_chars
        self._lock = threading.Lock()

    def _memory_path(self, session_id: str) -> str:
        s_dir = os.path.join(SESSIONS_DIR, session_id)
        os.makedirs(s_dir, exist_ok=True)
        return os.path.join(s_dir, "harness_memory.json")

    def _read_state(self, session_id: str) -> Dict[str, Any]:
        path = self._memory_path(session_id)
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict) and isinstance(data.get("messages"), list):
                        return data
            except Exception:
                pass
        return self._hydrate_from_session_store(session_id)

    def _hydrate_from_session_store(self, session_id: str) -> Dict[str, Any]:
        """Bootstrap harness memory from legacy SessionStore messages if present."""
        messages: List[Dict[str, Any]] = []
        try:
            past = SessionStore.get_messages(session_id)[-self.max_context_messages :]
            for pm in past:
                role = "user" if pm.get("sender") == "user" else "assistant"
                txt = (pm.get("text") or "").strip()
                if role == "assistant" and pm.get("toolCalls"):
                    tc_names = ", ".join(tc.get("name", "tool") for tc in pm["toolCalls"] if isinstance(tc, dict))
                    if tc_names:
                        txt = f"{txt}\n[Prior tools: {tc_names}]".strip()
                if txt:
                    # Keep strict alternating/valid message structure
                    if messages and messages[-1]["role"] == role:
                        messages[-1]["content"] = f"{messages[-1]['content']}\n{txt}"
                    else:
                        messages.append({"role": role, "content": txt})
        except Exception:
            pass
        return {
            "session_id": session_id,
            "summary": "",
            "compaction_count": 0,
            "updated_at": time.time(),
            "messages": messages,
        }

    def _write_state(self, session_id: str, state: Dict[str, Any]) -> None:
        state["updated_at"] = time.time()
        path = self._memory_path(session_id)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)

    def load_context(self, session_id: str) -> Tuple[List[Dict[str, Any]], str]:
        """Return `(messages, summary)` ready for the next LLM turn."""
        with self._lock:
            state = self._read_state(session_id)
            return list(state.get("messages") or []), str(state.get("summary") or "")

    def _compact_if_needed(self, state: Dict[str, Any]) -> None:
        msgs: List[Dict[str, Any]] = state.get("messages") or []
        serialized_len = len(json.dumps(msgs))
        if len(msgs) <= self.max_context_messages and serialized_len <= self.compact_trigger_chars:
            return

        keep_tail = min(10, max(2, len(msgs) // 2))
        split_idx = len(msgs) - keep_tail
        # Never split between an assistant tool_use and its matching user tool_result
        while split_idx > 0 and split_idx < len(msgs):
            cur = msgs[split_idx]
            if cur.get("role") == "user" and isinstance(cur.get("content"), list):
                split_idx -= 1
            else:
                break

        if split_idx <= 0:
            return

        older = msgs[:split_idx]
        recent = msgs[split_idx:]

        snippets: List[str] = []
        existing_summary = (state.get("summary") or "").strip()
        if existing_summary:
            snippets.append(existing_summary)
        for m in older:
            role = m.get("role", "user").upper()
            txt = _content_to_text(m.get("content"))
            if txt:
                snippets.append(f"- {role}: {txt[:220]}")

        combined = "\n".join(snippets[-24:])
        state["summary"] = combined[:4000]
        state["messages"] = recent
        state["compaction_count"] = int(state.get("compaction_count", 0)) + 1

    def save_turn(self, session_id: str, new_messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Replace or persist updated transcript after a completed agent turn, compacting if large."""
        with self._lock:
            state = self._read_state(session_id)
            state["messages"] = list(new_messages)
            self._compact_if_needed(state)
            self._write_state(session_id, state)
            return {
                "message_count": len(state["messages"]),
                "compaction_count": state.get("compaction_count", 0),
                "has_summary": bool(state.get("summary")),
            }

    def reset(self, session_id: str) -> None:
        """Clear harness memory for a session."""
        with self._lock:
            state = {
                "session_id": session_id,
                "summary": "",
                "compaction_count": 0,
                "updated_at": time.time(),
                "messages": [],
            }
            self._write_state(session_id, state)

    def get_stats(self, session_id: str) -> Dict[str, Any]:
        with self._lock:
            state = self._read_state(session_id)
            return {
                "session_id": session_id,
                "message_count": len(state.get("messages") or []),
                "compaction_count": state.get("compaction_count", 0),
                "has_summary": bool(state.get("summary")),
            }
