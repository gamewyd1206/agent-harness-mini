"""Core data structures for agent-harness-mini."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Message:
    role: str  # "system" | "user" | "assistant" | "tool"
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            serialized_calls: list[dict[str, Any]] = []
            for tc in self.tool_calls:
                item: dict[str, Any] = {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                if tc.metadata:
                    item["metadata"] = tc.metadata
                serialized_calls.append(item)
            data["tool_calls"] = serialized_calls
        if self.tool_call_id:
            data["tool_call_id"] = self.tool_call_id
        if self.name:
            data["name"] = self.name
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Message":
        calls = [
            ToolCall(
                id=tc["id"],
                name=tc["name"],
                arguments=dict(tc.get("arguments") or {}),
                metadata=dict(tc.get("metadata") or {}),
            )
            for tc in data.get("tool_calls") or []
        ]
        return cls(
            role=data["role"],
            content=data.get("content", ""),
            tool_calls=calls,
            tool_call_id=data.get("tool_call_id"),
            name=data.get("name"),
        )


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, other: "Usage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens


@dataclass
class ModelResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    finish_reason: str = "stop"
    raw: dict[str, Any] | None = None


@dataclass
class ToolResult:
    tool_call_id: str
    name: str
    output: str
    ok: bool = True
    duration_ms: float = 0.0
    blocked: bool = False


@dataclass
class Event:
    """Structured runtime event emitted during AgentRunner execution."""

    type: str
    step: int = 0
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunResult:
    run_id: str
    branch: str
    provider: str
    final_output: str
    steps: int
    stopped_reason: str  # "completed" | "max_steps" | "loop_detected" | "budget_exceeded" | "error"
    usage: Usage = field(default_factory=Usage)
    messages: list[Message] = field(default_factory=list)
    trace_path: str | None = None
