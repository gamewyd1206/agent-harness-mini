"""Core data structures for agent-harness-mini."""

from __future__ import annotations

import base64
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
import mimetypes
from pathlib import Path
import threading
from typing import Any
import uuid


@dataclass
class Attachment:
    """Multimodal attachment (image or document) passed in user messages."""

    media_type: str
    url: str | None = None
    data_base64: str | None = None
    name: str = ""

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"media_type": self.media_type}
        if self.url is not None:
            data["url"] = self.url
        if self.data_base64 is not None:
            data["data_base64"] = self.data_base64
        if self.name:
            data["name"] = self.name
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Attachment":
        return cls(
            media_type=data["media_type"],
            url=data.get("url"),
            data_base64=data.get("data_base64"),
            name=data.get("name", ""),
        )

    @classmethod
    def from_file(cls, path: str | Path, media_type: str | None = None) -> "Attachment":
        file_path = Path(path)
        guessed, _ = mimetypes.guess_type(file_path.name)
        resolved_type = media_type or guessed or "application/octet-stream"
        encoded = base64.b64encode(file_path.read_bytes()).decode("ascii")
        return cls(media_type=resolved_type, data_base64=encoded, name=file_path.name)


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
    attachments: list[Attachment] = field(default_factory=list)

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
        if self.attachments:
            data["attachments"] = [att.to_dict() for att in self.attachments]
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
        attachments = [Attachment.from_dict(att) for att in data.get("attachments") or []]
        return cls(
            role=data["role"],
            content=data.get("content", ""),
            tool_calls=calls,
            tool_call_id=data.get("tool_call_id"),
            name=data.get("name"),
            attachments=attachments,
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

    def wait(self, timeout: float | None = None) -> bool:
        return self._event.wait(timeout=timeout)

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
    stopped_reason: str  # "completed" | "max_steps" | "loop_detected" | "budget_exceeded" | "quota_exceeded" | "waiting_approval" | "cancelled" | "error"
    usage: Usage = field(default_factory=Usage)
    messages: list[Message] = field(default_factory=list)
    trace_path: str | None = None
    cost_usd: float = 0.0
    parsed_output: Any = None
    pending_approval: PendingApproval | None = None
    context: RunContext | None = None
    deliveries: list[Any] = field(default_factory=list)
    finish_reason: str = ""
    truncated: bool = False


_CURRENT_RUN_CONTEXT: ContextVar[RunContext | None] = ContextVar("agent_harness_run_context", default=None)


def get_current_context(default: RunContext | None = None) -> RunContext:
    """Return the active RunContext for the current thread/coroutine, or a fallback."""
    ctx = _CURRENT_RUN_CONTEXT.get()
    if ctx is not None:
        return ctx
    return default if default is not None else RunContext()


def set_current_context(context: RunContext) -> Token[RunContext | None]:
    """Bind RunContext into ContextVar for concurrency-safe request isolation."""
    return _CURRENT_RUN_CONTEXT.set(context)


def reset_current_context(token: Token[RunContext | None]) -> None:
    """Restore previous RunContext binding."""
    _CURRENT_RUN_CONTEXT.reset(token)
