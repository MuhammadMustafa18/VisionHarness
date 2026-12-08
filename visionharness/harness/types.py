"""Core data types and configuration for the VisionHarness Native Agentic Harness."""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class ToolSpec:
    """Schema and handler specification for a registered harness tool."""

    name: str
    description: str
    input_schema: Dict[str, Any]
    handler: Callable[[str, Dict[str, Any], Dict[str, Any]], Dict[str, Any]]
    required_fields: List[str] = field(default_factory=list)

    def to_anthropic_dict(self) -> Dict[str, Any]:
        """Serialize to Anthropic `/v1/messages` tool declaration format."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


@dataclass
class ToolCall:
    """Normalized tool invocation emitted by the LLM."""

    id: str
    name: str
    input: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResult:
    """Structured result returned after executing a tool."""

    tool_call_id: str
    name: str
    output: Dict[str, Any]
    duration_ms: float = 0.0
    is_error: bool = False


@dataclass
class HarnessConfig:
    """Runtime configuration for NativeAgentHarness."""

    max_iterations: int = 8
    max_tokens: int = 1536
    max_context_messages: int = 24
    compact_trigger_chars: int = 24000
    request_timeout: int = 120
    max_retries: int = 2
