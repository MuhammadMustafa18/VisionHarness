"""VisionOps Stdio MCP Server for ACP-compatible agent harnesses (Antigravity, Claude Code, Codex).

Exposes all registered VisionHarness tools over standard Model Context Protocol (JSON-RPC 2.0
over stdio) and dispatches tool executions to the local VisionHarness FastAPI backend
(`/api/tools/{tool_name}`), preserving session workspace state.
"""

import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, List

from visionharness.harness.tool_registry import ToolRegistry

API_URL = os.getenv("VISIONHARNESS_API_URL", "http://127.0.0.1:8000").rstrip("/")
SESSION_ID = os.getenv("VISIONHARNESS_SESSION_ID", "default_live")
SERVER_INFO = {"name": "visionops", "version": "0.1.0"}
PROTOCOL_VERSION = "2024-11-05"


def _build_mcp_tools() -> List[Dict[str, Any]]:
    registry = ToolRegistry()
    mcp_tools: List[Dict[str, Any]] = []
    for spec in registry.to_anthropic_tools():
        mcp_tools.append(
            {
                "name": spec["name"],
                "description": spec.get("description", ""),
                "inputSchema": spec.get("input_schema", {"type": "object", "properties": {}}),
            }
        )
    return mcp_tools


def _fetch_workspace(session_id: str) -> Dict[str, Any]:
    try:
        req = urllib.request.Request(
            f"{API_URL}/api/sessions/{session_id}/workspace",
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            if isinstance(data, dict):
                data.setdefault("session_id", session_id)
                return data
    except Exception:
        pass
    return {"session_id": session_id}


def _save_workspace(session_id: str, workspace: Dict[str, Any]) -> None:
    try:
        payload = json.dumps(workspace).encode("utf-8")
        req = urllib.request.Request(
            f"{API_URL}/api/sessions/{session_id}/workspace",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=5).read()
    except Exception:
        pass


def _call_vision_tool(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    sid = str(arguments.get("session_id") or SESSION_ID)
    workspace = _fetch_workspace(sid)
    payload = json.dumps({"input": arguments or {}, "workspace": workspace}).encode("utf-8")
    req = urllib.request.Request(
        f"{API_URL}/api/tools/{name}",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    updated_ws = data.get("workspace")
    if isinstance(updated_ws, dict):
        _save_workspace(sid, updated_ws)
    return data.get("output", data)


def _send(msg: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _handle_request(req: Dict[str, Any], tools_cache: List[Dict[str, Any]]) -> None:
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    # Notifications have no id and require no response
    if req_id is None:
        return

    if method == "initialize":
        _send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                },
            }
        )
        return

    if method == "ping":
        _send({"jsonrpc": "2.0", "id": req_id, "result": {}})
        return

    if method == "tools/list":
        _send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools_cache}})
        return

    if method == "tools/call":
        tool_name = params.get("name", "")
        arguments = params.get("arguments") or {}
        try:
            output = _call_vision_tool(tool_name, arguments)
            is_err = isinstance(output, dict) and (
                bool(output.get("error")) or output.get("status") in ("error", "failed", "incompatible", "not_found")
            )
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(output, indent=2)}],
                        "isError": is_err,
                    },
                }
            )
        except Exception as exc:
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                        "isError": True,
                    },
                }
            )
        return

    _send(
        {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    )


def main() -> None:
    tools_cache = _build_mcp_tools()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(req, dict):
            _handle_request(req, tools_cache)


if __name__ == "__main__":
    main()
