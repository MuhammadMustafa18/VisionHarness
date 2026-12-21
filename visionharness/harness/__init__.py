"""Native Python Agentic AI Harness for VisionHarness."""

from importlib import import_module

__all__ = [
    "NativeAgentHarness",
    "LLMClient",
    "SessionMemory",
    "ToolRegistry",
    "HarnessConfig",
    "ToolSpec",
    "ToolCall",
    "ToolResult",
]


def __getattr__(name):
    modules = {
        "NativeAgentHarness": "agent_loop",
        "LLMClient": "llm_client",
        "SessionMemory": "memory",
        "ToolRegistry": "tool_registry",
        "HarnessConfig": "types",
        "ToolSpec": "types",
        "ToolCall": "types",
        "ToolResult": "types",
    }
    if name not in modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{modules[name]}"), name)
    globals()[name] = value
    return value
