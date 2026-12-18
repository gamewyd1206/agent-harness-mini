"""Core data structures for agent-harness-mini."""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Any
import uuid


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
class RunContext:
    """Per-request enterprise context propagated through Runner, Hooks, Tools, and Storage."""

    tenant_id: str = "default"
    user_id: str = "anonymous"
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    roles: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.roles = tuple(self.roles)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "trace_id": self.trace_id,
            "roles": list(self.roles),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunContext":
        return cls(
            tenant_id=data.get("tenant_id", "default"),
            user_id=data.get("user_id", "anonymous"),
            trace_id=data.get("trace_id") or uuid.uuid4().hex[:16],
            roles=tuple(data.get("roles") or ()),
            metadata=dict(data.get("metadata") or {}),
        )


class CancelToken:
    """Thread-safe cooperative cancellation token for interrupting long runs."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._reason = ""

    def cancel(self, reason: str = "cancelled by caller") -> None:
        self._reason = reason
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str:
        return self._reason or "cancelled by caller"


@dataclass
class PendingApproval:
    """Serialized pause checkpoint when a tool call requires external human approval."""

    step: int
    tool_calls: list[ToolCall]
    call_index: int
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        serialized_calls: list[dict[str, Any]] = []
        for tc in self.tool_calls:
            item: dict[str, Any] = {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
            if tc.metadata:
                item["metadata"] = tc.metadata
            serialized_calls.append(item)
        return {
            "step": self.step,
            "tool_calls": serialized_calls,
            "call_index": self.call_index,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PendingApproval":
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
            step=int(data["step"]),
            tool_calls=calls,
            call_index=int(data["call_index"]),
            reason=data.get("reason", ""),
        )


@dataclass
class RunResult:
    run_id: str
    branch: str
    provider: str
    final_output: str
    steps: int
    stopped_reason: str  # "completed" | "max_steps" | "loop_detected" | "budget_exceeded" | "waiting_approval" | "cancelled" | "error"
    usage: Usage = field(default_factory=Usage)
    messages: list[Message] = field(default_factory=list)
    trace_path: str | None = None
    cost_usd: float = 0.0
    parsed_output: Any = None
    pending_approval: PendingApproval | None = None
    context: RunContext | None = None
    deliveries: list[Any] = field(default_factory=list)
