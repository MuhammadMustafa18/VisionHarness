"""Streaming Anthropic-compatible SSE LLM client with retry and abort support."""

import json
import os
import threading
import time
from typing import Any, Dict, Generator, List, Optional

import requests
from dotenv import load_dotenv


class LLMClient:
    """Streams `/v1/messages` responses and normalizes text, thinking, and tool_use blocks."""

    def __init__(self, request_timeout: int = 120, max_retries: int = 2):
        load_dotenv(override=False)
        self.request_timeout = request_timeout
        self.max_retries = max_retries

    @property
    def base_url(self) -> str:
        return os.getenv("ANTHROPIC_BASE_URL", "").rstrip("/")

    @property
    def auth_token(self) -> str:
        return os.getenv("ANTHROPIC_AUTH_TOKEN") or os.getenv("ANTHROPIC_API_KEY") or ""

    @property
    def model(self) -> str:
        return (
            os.getenv("ANTHROPIC_MODEL")
            or os.getenv("ANTHROPIC_DEFAULT_SONNET_MODEL")
            or "mimo-v2.6-flash"
        )

    def _open_stream(self, payload: Dict[str, Any]) -> requests.Response:
        url = f"{self.base_url}/v1/messages"
        headers = {
            "x-api-key": self.auth_token,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    stream=True,
                    timeout=(10, self.request_timeout),
                )
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    resp.close()
                    time.sleep(0.8 * (2**attempt))
                    continue
                resp.raise_for_status()
                return resp
            except requests.RequestException as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(0.8 * (2**attempt))
                    continue
                raise
        raise RuntimeError(str(last_exc or "Failed to connect to LLM API"))

    def stream_messages(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        max_tokens: int = 1536,
        abort_event: Optional[threading.Event] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """Stream one LLM turn and yield normalized delta, tool_use_complete, and turn_complete events."""
        if not self.base_url or not self.auth_token:
            yield {
                "type": "error",
                "message": "ANTHROPIC_BASE_URL or ANTHROPIC_AUTH_TOKEN is not configured in .env.",
            }
            return

        payload: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "stream": True,
            "system": system_prompt,
            "tools": tools,
            "messages": messages,
        }

        try:
            resp = self._open_stream(payload)
        except Exception as exc:
            yield {"type": "error", "message": f"LLM API connection error: {exc}"}
            return

        content: List[Dict[str, Any]] = []
        emitted_tool_ids = set()

        def _ensure_slot(idx: int, btype: str) -> Dict[str, Any]:
            while len(content) <= idx:
                content.append({})
            if not content[idx]:
                if btype == "thinking":
                    content[idx] = {"type": "thinking", "thinking": ""}
                elif btype == "tool_use":
                    content[idx] = {"type": "tool_use", "id": "", "name": "", "input": {}}
                else:
                    content[idx] = {"type": "text", "text": ""}
            return content[idx]

        try:
            for raw_line in resp.iter_lines():
                if abort_event and abort_event.is_set():
                    yield {"type": "aborted"}
                    return
                if not raw_line:
                    continue
                line = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else raw_line
                if not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                except Exception:
                    continue

                etype = event.get("type")
                if etype == "content_block_start":
                    idx = int(event.get("index", len(content)))
                    cb = event.get("content_block") or {}
                    btype = cb.get("type", "text")
                    while len(content) <= idx:
                        content.append({})
                    if btype == "thinking":
                        content[idx] = {"type": "thinking", "thinking": cb.get("thinking", "")}
                    elif btype == "tool_use":
                        content[idx] = {
                            "type": "tool_use",
                            "id": cb.get("id", ""),
                            "name": cb.get("name", ""),
                            "input": cb.get("input") or {},
                        }
                    else:
                        content[idx] = {"type": "text", "text": cb.get("text", "")}

                elif etype == "content_block_delta":
                    idx = int(event.get("index", 0))
                    delta = event.get("delta") or {}
                    dtype = delta.get("type")
                    if dtype == "text_delta":
                        block = _ensure_slot(idx, "text")
                        piece = delta.get("text", "")
                        if piece:
                            block["text"] = (block.get("text") or "") + piece
                            yield {"type": "text", "delta": piece}
                    elif dtype == "thinking_delta":
                        block = _ensure_slot(idx, "thinking")
                        piece = delta.get("thinking", "")
                        if piece:
                            block["thinking"] = (block.get("thinking") or "") + piece
                            yield {"type": "thinking", "delta": piece}
                    elif dtype == "input_json_delta":
                        block = _ensure_slot(idx, "tool_use")
                        block["_json"] = (block.get("_json") or "") + (delta.get("partial_json") or "")

                elif etype == "content_block_stop":
                    idx = int(event.get("index", 0))
                    if 0 <= idx < len(content) and content[idx].get("type") == "tool_use":
                        block = content[idx]
                        raw_json = block.pop("_json", "")
                        if raw_json:
                            try:
                                block["input"] = json.loads(raw_json)
                            except Exception:
                                block["input"] = block.get("input") or {}
                        tid = block.get("id")
                        if tid and block.get("name") and tid not in emitted_tool_ids:
                            emitted_tool_ids.add(tid)
                            yield {
                                "type": "tool_use_complete",
                                "id": tid,
                                "name": block["name"],
                                "input": block.get("input") or {},
                            }

                elif etype == "error":
                    err = event.get("error") or {}
                    yield {"type": "error", "message": err.get("message", "LLM stream error")}
                    return
        except Exception as exc:
            yield {"type": "error", "message": f"LLM stream interrupted: {exc}"}
            return
        finally:
            resp.close()

        # Finalize any trailing tool_use blocks that missed content_block_stop
        clean_content: List[Dict[str, Any]] = []
        for block in content:
            if not block:
                continue
            if block.get("type") == "tool_use":
                raw_json = block.pop("_json", "")
                if raw_json:
                    try:
                        block["input"] = json.loads(raw_json)
                    except Exception:
                        block["input"] = block.get("input") or {}
                tid = block.get("id")
                if tid and block.get("name") and tid not in emitted_tool_ids:
                    emitted_tool_ids.add(tid)
                    yield {
                        "type": "tool_use_complete",
                        "id": tid,
                        "name": block["name"],
                        "input": block.get("input") or {},
                    }
            clean_content.append(block)

        yield {"type": "turn_complete", "content": clean_content}
