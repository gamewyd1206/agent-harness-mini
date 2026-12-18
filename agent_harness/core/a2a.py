"""Zero-dependency A2A (Agent2Agent Protocol) server adapter, discovery card, task store, and client."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import threading
from typing import Any, Callable, Iterator, Protocol, runtime_checkable
from urllib import error as urllib_error, request as urllib_request
import uuid

from ..providers.base import ProviderHTTPError, post_json, post_sse
from .a2ui import A2UIUserAction, render_approval_surface, render_result_surface
from .runner import AgentRunner
from .session import Session
from .storage import MemorySessionStore, SessionStore
from .tools import ToolSpec, tool
from .types import Attachment, CancelToken, RunContext, RunResult


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class A2ASkill:
    """Capability advertised inside an A2A AgentCard."""

    id: str
    name: str
    description: str
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "A2ASkill":
        return cls(
            id=str(data.get("id") or data.get("name") or "skill"),
            name=str(data.get("name") or data.get("id") or "skill"),
            description=str(data.get("description") or ""),
            tags=list(data.get("tags") or []),
        )


@dataclass
class A2AAgentCard:
    """A2A Agent Card metadata served at /.well-known/agent-card.json."""

    name: str
    description: str
    url: str
    version: str = "1.2.0"
    protocol_version: str = "0.3.0"
    streaming: bool = True
    push_notifications: bool = False
    skills: list[A2ASkill] = field(default_factory=list)
    default_input_modes: tuple[str, ...] = ("text/plain", "application/json")
    default_output_modes: tuple[str, ...] = ("text/plain", "application/json", "application/a2ui+json")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "url": self.url,
            "version": self.version,
            "protocolVersion": self.protocol_version,
            "capabilities": {
                "streaming": self.streaming,
                "pushNotifications": self.push_notifications,
                "stateTransitionHistory": True,
            },
            "supportedInterfaces": [
                {"protocolBinding": "JSONRPC", "protocolVersion": "1.0", "url": self.url}
            ],
            "defaultInputModes": list(self.default_input_modes),
            "defaultOutputModes": list(self.default_output_modes),
            "skills": [s.to_dict() for s in self.skills],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "A2AAgentCard":
        caps = data.get("capabilities") or {}
        url = str(data.get("url") or "")
        if not url:
            interfaces = data.get("supportedInterfaces") or []
            if interfaces and isinstance(interfaces[0], dict):
                url = str(interfaces[0].get("url") or "")
        return cls(
            name=str(data.get("name") or "agent"),
            description=str(data.get("description") or ""),
            url=url,
            version=str(data.get("version") or "1.0.0"),
            protocol_version=str(data.get("protocolVersion") or "0.3.0"),
            streaming=bool(caps.get("streaming", True)),
            push_notifications=bool(caps.get("pushNotifications", False)),
            skills=[A2ASkill.from_dict(s) for s in (data.get("skills") or []) if isinstance(s, dict)],
            default_input_modes=tuple(data.get("defaultInputModes") or ("text/plain", "application/json")),
            default_output_modes=tuple(data.get("defaultOutputModes") or ("text/plain", "application/json")),
        )


@dataclass
class A2APart:
    """Typed content part within an A2A Message or Artifact (text, data, or file)."""

    kind: str = "text"
    text: str | None = None
    data: dict[str, Any] | None = None
    file: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        if self.kind == "data":
            return {"kind": "data", "data": dict(self.data or {})}
        if self.kind == "file":
            return {"kind": "file", "file": dict(self.file or {})}
        return {"kind": "text", "text": self.text or ""}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "A2APart":
        kind = str(raw.get("kind") or raw.get("type") or "text")
        if kind == "data":
            return cls(kind="data", data=dict(raw.get("data") or {}))
        if kind == "file":
            return cls(kind="file", file=dict(raw.get("file") or {}))
        return cls(kind="text", text=str(raw.get("text") or ""))


@dataclass
class A2AMessage:
    """Standard A2A conversation message exchanged between caller and agent."""

    role: str
    parts: list[A2APart]
    message_id: str = field(default_factory=lambda: f"msg_{uuid.uuid4().hex[:10]}")
    task_id: str | None = None
    context_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": "message",
            "messageId": self.message_id,
            "role": self.role,
            "parts": [p.to_dict() for p in self.parts],
        }
        if self.task_id:
            out["taskId"] = self.task_id
        if self.context_id:
            out["contextId"] = self.context_id
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "A2AMessage":
        return cls(
            role=str(raw.get("role") or "user"),
            parts=[A2APart.from_dict(p) for p in (raw.get("parts") or []) if isinstance(p, dict)],
            message_id=str(raw.get("messageId") or f"msg_{uuid.uuid4().hex[:10]}"),
            task_id=raw.get("taskId"),
            context_id=raw.get("contextId"),
        )


@dataclass
class A2AArtifact:
    """Output artifact attached to a completed or updated A2A Task."""

    artifact_id: str
    name: str
    parts: list[A2APart]
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifactId": self.artifact_id,
            "name": self.name,
            "description": self.description,
            "parts": [p.to_dict() for p in self.parts],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "A2AArtifact":
        return cls(
            artifact_id=str(raw.get("artifactId") or f"art_{uuid.uuid4().hex[:8]}"),
            name=str(raw.get("name") or "result"),
            parts=[A2APart.from_dict(p) for p in (raw.get("parts") or []) if isinstance(p, dict)],
            description=str(raw.get("description") or ""),
            metadata=dict(raw.get("metadata") or {}),
        )


@dataclass
class A2ATaskStatus:
    """Lifecycle status of an A2A Task."""

    state: str  # "submitted" | "working" | "input-required" | "completed" | "failed" | "canceled"
    message: A2AMessage | None = None
    timestamp: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"state": self.state, "timestamp": self.timestamp}
        if self.message is not None:
            out["message"] = self.message.to_dict()
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "A2ATaskStatus":
        msg_raw = raw.get("message")
        return cls(
            state=str(raw.get("state") or "submitted"),
            message=A2AMessage.from_dict(msg_raw) if isinstance(msg_raw, dict) else None,
            timestamp=str(raw.get("timestamp") or _utc_now()),
        )


@dataclass
class A2ATask:
    """Stateful A2A Task object tracking status, message history, and artifacts."""

    id: str
    context_id: str
    status: A2ATaskStatus
    artifacts: list[A2AArtifact] = field(default_factory=list)
    history: list[A2AMessage] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def primary_text(self) -> str:
        texts: list[str] = []
        if self.status.message:
            texts.extend(p.text for p in self.status.message.parts if p.kind == "text" and p.text)
        if not texts:
            for art in self.artifacts:
                texts.extend(p.text for p in art.parts if p.kind == "text" and p.text)
        return "\n".join(texts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "task",
            "id": self.id,
            "contextId": self.context_id,
            "status": self.status.to_dict(),
            "artifacts": [a.to_dict() for a in self.artifacts],
            "history": [m.to_dict() for m in self.history],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "A2ATask":
        return cls(
            id=str(raw["id"]),
            context_id=str(raw.get("contextId") or ""),
            status=A2ATaskStatus.from_dict(raw.get("status") or {}),
            artifacts=[A2AArtifact.from_dict(a) for a in (raw.get("artifacts") or []) if isinstance(a, dict)],
            history=[A2AMessage.from_dict(m) for m in (raw.get("history") or []) if isinstance(m, dict)],
            metadata=dict(raw.get("metadata") or {}),
        )


def map_stopped_reason_to_a2a_state(stopped_reason: str) -> str:
    """Map AgentRunner.stopped_reason onto standard A2A task states."""
    if stopped_reason == "completed":
        return "completed"
    if stopped_reason == "waiting_approval":
        return "input-required"
    if stopped_reason == "cancelled":
        return "canceled"
    return "failed"


def build_agent_card(
    runner: AgentRunner,
    *,
    base_url: str,
    name: str | None = None,
    description: str | None = None,
    extra_skills: list[A2ASkill] | None = None,
) -> A2AAgentCard:
    """Build an A2AAgentCard from an AgentRunner's branch, prompt, and registered tools."""
    from .. import __version__

    skills = [
        A2ASkill(id=spec.name, name=spec.name, description=spec.description, tags=[runner.branch_name])
        for spec in runner.tools.list_specs()
    ]
    if extra_skills:
        skills.extend(extra_skills)
    rpc_url = base_url.rstrip("/") + "/a2a"
    return A2AAgentCard(
        name=name or f"agent-harness:{runner.branch_name}",
        description=description or runner.system_prompt[:240],
        url=rpc_url,
        version=__version__,
        skills=skills,
    )


@runtime_checkable
class A2ATaskStore(Protocol):
    def save(self, task: A2ATask) -> None: ...

    def get(self, task_id: str) -> A2ATask | None: ...


class MemoryA2ATaskStore:
    """Thread-safe LRU-bounded in-memory A2ATaskStore."""

    def __init__(self, *, max_tasks: int = 1000) -> None:
        self.max_tasks = max(1, max_tasks)
        self._lock = threading.Lock()
        self._tasks: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def save(self, task: A2ATask) -> None:
        snap = task.to_dict()
        with self._lock:
            self._tasks[task.id] = snap
            self._tasks.move_to_end(task.id)
            while len(self._tasks) > self.max_tasks:
                self._tasks.popitem(last=False)

    def get(self, task_id: str) -> A2ATask | None:
        with self._lock:
            raw = self._tasks.get(task_id)
            if raw is None:
                return None
            self._tasks.move_to_end(task_id)
            return A2ATask.from_dict(raw)


def _rpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _rpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


class A2AServerAdapter:
    """Adapts an AgentRunner into standard A2A JSON-RPC 2.0 + SSE task handling."""

    _SEND_METHODS = frozenset({"message/send", "SendMessage", "tasks/send"})
    _STREAM_METHODS = frozenset({"message/stream", "SendStreamingMessage"})
    _GET_METHODS = frozenset({"tasks/get", "GetTask"})
    _CANCEL_METHODS = frozenset({"tasks/cancel", "CancelTask"})

    def __init__(
        self,
        runner: AgentRunner,
        *,
        task_store: A2ATaskStore | None = None,
        session_store: SessionStore | None = None,
        base_url: str = "http://127.0.0.1:8080",
        card_name: str | None = None,
        card_description: str | None = None,
    ) -> None:
        self.runner = runner
        self.task_store: A2ATaskStore = task_store or MemoryA2ATaskStore()
        self.session_store: SessionStore = session_store or runner.session_store or MemorySessionStore()
        self.base_url = base_url.rstrip("/")
        self.card_name = card_name
        self.card_description = card_description
        self._cancel_lock = threading.Lock()
        self._cancel_tokens: dict[str, CancelToken] = {}

    def agent_card(self, base_url: str | None = None) -> A2AAgentCard:
        return build_agent_card(
            self.runner,
            base_url=base_url or self.base_url,
            name=self.card_name,
            description=self.card_description,
        )

    @staticmethod
    def _extract_input(msg: A2AMessage) -> tuple[str, list[Attachment], A2UIUserAction | None]:
        texts: list[str] = []
        attachments: list[Attachment] = []
        action: A2UIUserAction | None = None
        for part in msg.parts:
            if part.kind == "text" and part.text:
                texts.append(part.text)
            elif part.kind == "data" and isinstance(part.data, dict):
                if "userAction" in part.data:
                    action = A2UIUserAction.from_dict(part.data)
                else:
                    texts.append(json.dumps(part.data, ensure_ascii=False))
            elif part.kind == "file" and isinstance(part.file, dict):
                f = part.file
                attachments.append(
                    Attachment(
                        media_type=str(f.get("mimeType") or f.get("media_type") or "application/octet-stream"),
                        url=f.get("uri") or f.get("url"),
                        data_base64=f.get("bytes") or f.get("data_base64"),
                        name=str(f.get("name") or ""),
                    )
                )
        return "\n".join(texts).strip(), attachments, action

    @staticmethod
    def _approval_from_input(prompt: str, action: A2UIUserAction | None) -> tuple[bool, str] | None:
        if action is not None and action.name in {"approve", "reject"}:
            return (action.name == "approve", str(action.context.get("note") or ""))
        lowered = prompt.strip().lower()
        if lowered in {"approve", "approved", "yes", "y", "true"}:
            return (True, prompt)
        if lowered in {"reject", "rejected", "deny", "no", "n", "false"}:
            return (False, prompt)
        return None

    def _finalize_task(
        self,
        task_id: str,
        context_id: str,
        incoming: A2AMessage,
        existing_history: list[A2AMessage],
        res: RunResult,
        tenant_id: str,
        *,
        include_a2ui: bool,
    ) -> A2ATask:
        a2a_state = map_stopped_reason_to_a2a_state(res.stopped_reason)
        reply_parts = [A2APart(kind="text", text=res.final_output or res.stopped_reason)]
        if res.parsed_output is not None:
            reply_parts.append(A2APart(kind="data", data={"parsed_output": res.parsed_output}))

        artifacts: list[A2AArtifact] = []
        if include_a2ui or a2a_state == "input-required":
            surface_msgs = render_result_surface(res, session_id=context_id)
            artifacts.append(
                A2AArtifact(
                    artifact_id=f"a2ui_{res.run_id}",
                    name="a2ui-surface",
                    description="Declarative A2UI surface messages",
                    parts=[A2APart(kind="data", data={"a2ui": surface_msgs})],
                    metadata={"mimeType": "application/a2ui+json"},
                )
            )
        if res.final_output and a2a_state == "completed":
            artifacts.append(
                A2AArtifact(
                    artifact_id=f"out_{res.run_id}",
                    name="response",
                    parts=[A2APart(kind="text", text=res.final_output)],
                )
            )

        agent_msg = A2AMessage(role="agent", parts=reply_parts, task_id=task_id, context_id=context_id)
        task = A2ATask(
            id=task_id,
            context_id=context_id,
            status=A2ATaskStatus(state=a2a_state, message=agent_msg),
            artifacts=artifacts,
            history=[*existing_history, incoming, agent_msg],
            metadata={
                "tenant_id": tenant_id,
                "run_id": res.run_id,
                "stopped_reason": res.stopped_reason,
                "steps": res.steps,
                "total_tokens": res.usage.total_tokens,
                "cost_usd": res.cost_usd,
            },
        )
        self.task_store.save(task)
        return task

    def _prepare_execution(
        self, payload: dict[str, Any], context: RunContext | None
    ) -> tuple[str, str, A2AMessage, list[A2AMessage], Session, RunContext, bool, dict[str, Any] | None]:
        params = payload.get("params") or {}
        msg_raw = params.get("message")
        if not isinstance(msg_raw, dict):
            return "", "", A2AMessage(role="user", parts=[]), [], Session(), RunContext(), False, _rpc_error(payload.get("id"), -32602, "Invalid params: 'message' object is required.")

        incoming = A2AMessage.from_dict(msg_raw)
        task_id = str(params.get("id") or incoming.task_id or f"task_{uuid.uuid4().hex[:10]}")
        meta = params.get("metadata") or {}
        ctx = context or (RunContext.from_dict(meta["context"]) if isinstance(meta.get("context"), dict) else RunContext())
        existing = self.task_store.get(task_id)
        if existing is not None:
            owner_tenant = str(existing.metadata.get("tenant_id", "default"))
            if owner_tenant != ctx.tenant_id:
                return "", "", incoming, [], Session(), ctx, False, _rpc_error(payload.get("id"), -32003, "Forbidden: task belongs to another tenant.")
        context_id = str(incoming.context_id or params.get("contextId") or (existing.context_id if existing else f"ctx_{task_id}"))
        incoming.task_id = task_id
        incoming.context_id = context_id

        session = self.session_store.load(context_id)
        if session is not None and session.tenant_id != ctx.tenant_id:
            return "", "", incoming, [], Session(), ctx, False, _rpc_error(payload.get("id"), -32003, "Forbidden: session belongs to another tenant.")
        if session is None:
            session = Session(session_id=context_id, branch=self.runner.branch_name, tenant_id=ctx.tenant_id)
        include_a2ui = bool(meta.get("a2ui", False))
        history = list(existing.history) if existing else []
        return task_id, context_id, incoming, history, session, ctx, include_a2ui, None

    def handle_jsonrpc(self, payload: dict[str, Any], *, context: RunContext | None = None) -> dict[str, Any]:
        req_id = payload.get("id")
        method = str(payload.get("method") or "")
        params = payload.get("params") or {}

        if method in self._GET_METHODS:
            task_id = str(params.get("id") or params.get("taskId") or "")
            task = self.task_store.get(task_id)
            if task is None:
                return _rpc_error(req_id, -32001, f"Task '{task_id}' not found.")
            if context is not None and str(task.metadata.get("tenant_id", "default")) != context.tenant_id:
                return _rpc_error(req_id, -32003, "Forbidden: task belongs to another tenant.")
            return _rpc_result(req_id, task.to_dict())

        if method in self._CANCEL_METHODS:
            task_id = str(params.get("id") or params.get("taskId") or "")
            task = self.task_store.get(task_id)
            if task is None:
                return _rpc_error(req_id, -32001, f"Task '{task_id}' not found.")
            if context is not None and str(task.metadata.get("tenant_id", "default")) != context.tenant_id:
                return _rpc_error(req_id, -32003, "Forbidden: task belongs to another tenant.")
            with self._cancel_lock:
                tok = self._cancel_tokens.get(task_id)
            if tok is not None:
                tok.cancel("cancelled via A2A tasks/cancel")
            task.status = A2ATaskStatus(state="canceled")
            self.task_store.save(task)
            return _rpc_result(req_id, task.to_dict())

        if method not in self._SEND_METHODS:
            return _rpc_error(req_id, -32601, f"Method '{method}' not found.")

        task_id, context_id, incoming, history, session, ctx, include_a2ui, err = self._prepare_execution(payload, context)
        if err is not None:
            return err

        prompt, atts, action = self._extract_input(incoming)
        token = CancelToken()
        with self._cancel_lock:
            self._cancel_tokens[task_id] = token
        try:
            approval = self._approval_from_input(prompt, action)
            if session.pending_approval is not None and approval is not None:
                res = self.runner.resume(
                    session,
                    approved=approval[0],
                    approver_note=approval[1],
                    context=ctx,
                    cancel_token=token,
                )
            else:
                res = self.runner.run(
                    prompt or (action.name if action else ""),
                    attachments=atts or None,
                    session=session,
                    context=ctx,
                    cancel_token=token,
                )
            self.session_store.save(session)
        finally:
            with self._cancel_lock:
                self._cancel_tokens.pop(task_id, None)

        task = self._finalize_task(task_id, context_id, incoming, history, res, ctx.tenant_id, include_a2ui=include_a2ui)
        return _rpc_result(req_id, task.to_dict())

    def stream_jsonrpc(self, payload: dict[str, Any], *, context: RunContext | None = None) -> Iterator[dict[str, Any]]:
        req_id = payload.get("id")
        method = str(payload.get("method") or "")
        if method not in self._STREAM_METHODS:
            yield _rpc_error(req_id, -32601, f"Streaming method '{method}' not supported.")
            return

        task_id, context_id, incoming, history, session, ctx, include_a2ui, err = self._prepare_execution(payload, context)
        if err is not None:
            yield err
            return

        prompt, atts, action = self._extract_input(incoming)
        token = CancelToken()
        with self._cancel_lock:
            self._cancel_tokens[task_id] = token

        yield _rpc_result(
            req_id,
            {
                "kind": "status-update",
                "taskId": task_id,
                "contextId": context_id,
                "status": A2ATaskStatus(state="working").to_dict(),
                "final": False,
            },
        )

        final_res: RunResult | None = None
        try:
            approval = self._approval_from_input(prompt, action)
            if session.pending_approval is not None and approval is not None:
                events = self.runner.resume_stream(
                    session,
                    approved=approval[0],
                    approver_note=approval[1],
                    context=ctx,
                    cancel_token=token,
                    stream_tokens=True,
                )
            else:
                events = self.runner.run_stream(
                    prompt or (action.name if action else ""),
                    attachments=atts or None,
                    session=session,
                    context=ctx,
                    cancel_token=token,
                    stream_tokens=True,
                )

            for ev in events:
                if ev.type == "text_delta":
                    delta = str(ev.data.get("delta") or "")
                    if delta:
                        yield _rpc_result(
                            req_id,
                            {
                                "kind": "artifact-update",
                                "taskId": task_id,
                                "contextId": context_id,
                                "artifact": A2AArtifact(
                                    artifact_id=f"stream_{task_id}",
                                    name="response",
                                    parts=[A2APart(kind="text", text=delta)],
                                ).to_dict(),
                                "append": True,
                            },
                        )
                elif ev.type == "run_end" and isinstance(ev.data.get("result"), RunResult):
                    final_res = ev.data["result"]
            self.session_store.save(session)
        finally:
            with self._cancel_lock:
                self._cancel_tokens.pop(task_id, None)

        if final_res is None:
            yield _rpc_error(req_id, -32603, "Run stream ended without RunResult.")
            return

        task = self._finalize_task(task_id, context_id, incoming, history, final_res, ctx.tenant_id, include_a2ui=include_a2ui)
        for art in task.artifacts:
            yield _rpc_result(
                req_id,
                {"kind": "artifact-update", "taskId": task_id, "contextId": context_id, "artifact": art.to_dict()},
            )
        yield _rpc_result(
            req_id,
            {
                "kind": "status-update",
                "taskId": task_id,
                "contextId": context_id,
                "status": task.status.to_dict(),
                "final": True,
            },
        )


class A2AClient:
    """Zero-dependency client for discovering and invoking remote A2A agents."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        headers: dict[str, str] | None = None,
        timeout_s: float = 60.0,
        http_get: Callable[[str, dict[str, str], float], dict[str, Any]] | None = None,
        http_post: Callable[..., dict[str, Any]] = post_json,
        http_stream: Callable[..., Iterator[tuple[str | None, str]]] = post_sse,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.headers = dict(headers or {})
        self.timeout_s = timeout_s
        self.http_get = http_get
        self.http_post = http_post
        self.http_stream = http_stream
        self._card: A2AAgentCard | None = None

    def _build_headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        merged = {"Content-Type": "application/json", **self.headers}
        if self.api_key:
            merged["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            merged.update(extra)
        return merged

    def _default_get(self, url: str, headers: dict[str, str], timeout_s: float) -> dict[str, Any]:
        req = urllib_request.Request(url, headers=headers, method="GET")
        try:
            with urllib_request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib_error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ProviderHTTPError(exc.code, url, detail) from exc

    def _rpc_url(self) -> str:
        if self._card is not None and self._card.url:
            return self._card.url
        return f"{self.base_url}/a2a"

    def discover(self, *, extra_headers: dict[str, str] | None = None) -> A2AAgentCard:
        getter = self.http_get or self._default_get
        hdrs = self._build_headers(extra_headers)
        for suffix in ("/.well-known/agent-card.json", "/.well-known/agent.json"):
            try:
                data = getter(f"{self.base_url}{suffix}", hdrs, self.timeout_s)
                self._card = A2AAgentCard.from_dict(data)
                return self._card
            except ProviderHTTPError as exc:
                if exc.status_code == 404 and suffix == "/.well-known/agent-card.json":
                    continue
                raise
        raise RuntimeError(f"Failed to discover A2A agent card from {self.base_url}")

    def _rpc_call(self, method: str, params: dict[str, Any], *, extra_headers: dict[str, str] | None = None) -> dict[str, Any]:
        req_id = uuid.uuid4().hex[:12]
        payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        resp = self.http_post(self._rpc_url(), payload, self._build_headers(extra_headers), self.timeout_s)
        if "error" in resp and resp["error"] is not None:
            err = resp["error"]
            raise RuntimeError(f"A2A error {err.get('code')}: {err.get('message')}")
        return dict(resp.get("result") or {})

    def send_message(
        self,
        text: str,
        *,
        task_id: str | None = None,
        context_id: str | None = None,
        data: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> A2ATask:
        parts: list[dict[str, Any]] = []
        if text:
            parts.append({"kind": "text", "text": text})
        if data is not None:
            parts.append({"kind": "data", "data": data})
        msg: dict[str, Any] = {"messageId": f"msg_{uuid.uuid4().hex[:10]}", "role": "user", "parts": parts}
        if task_id:
            msg["taskId"] = task_id
        if context_id:
            msg["contextId"] = context_id
        params: dict[str, Any] = {"message": msg}
        if task_id:
            params["id"] = task_id
        if metadata:
            params["metadata"] = metadata
        result = self._rpc_call("message/send", params, extra_headers=extra_headers)
        return A2ATask.from_dict(result)

    def stream_message(
        self,
        text: str,
        *,
        task_id: str | None = None,
        context_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> Iterator[dict[str, Any]]:
        msg: dict[str, Any] = {
            "messageId": f"msg_{uuid.uuid4().hex[:10]}",
            "role": "user",
            "parts": [{"kind": "text", "text": text}],
        }
        if task_id:
            msg["taskId"] = task_id
        if context_id:
            msg["contextId"] = context_id
        params: dict[str, Any] = {"message": msg}
        if metadata:
            params["metadata"] = metadata
        payload = {"jsonrpc": "2.0", "id": uuid.uuid4().hex[:12], "method": "message/stream", "params": params}
        for _ev_name, raw_data in self.http_stream(self._rpc_url(), payload, self._build_headers(extra_headers), self.timeout_s):
            stripped = raw_data.strip()
            if not stripped or stripped == "[DONE]":
                continue
            frame = json.loads(stripped)
            if "error" in frame and frame["error"] is not None:
                err = frame["error"]
                raise RuntimeError(f"A2A stream error {err.get('code')}: {err.get('message')}")
            yield dict(frame.get("result") or {})

    def get_task(self, task_id: str, *, extra_headers: dict[str, str] | None = None) -> A2ATask:
        return A2ATask.from_dict(self._rpc_call("tasks/get", {"id": task_id}, extra_headers=extra_headers))

    def cancel_task(self, task_id: str, *, extra_headers: dict[str, str] | None = None) -> A2ATask:
        return A2ATask.from_dict(self._rpc_call("tasks/cancel", {"id": task_id}, extra_headers=extra_headers))

    def to_tool_spec(self, *, name: str | None = None, description: str | None = None) -> ToolSpec:
        """Wrap this remote A2A agent as a local ToolSpec with RunContext header forwarding."""
        tool_name = name or (self._card.name.replace(":", "_").replace(" ", "_") if self._card else "call_a2a_agent")
        desc = description or (self._card.description if self._card else f"Delegate task to remote A2A agent at {self.base_url}.")

        @tool(name=tool_name, description=desc)
        def _call_remote_agent(prompt: str, ctx: RunContext | None = None) -> dict[str, Any]:
            extra: dict[str, str] = {}
            if ctx is not None:
                extra["X-Tenant-ID"] = ctx.tenant_id
                extra["X-Request-ID"] = ctx.trace_id
            task = self.send_message(prompt, extra_headers=extra or None)
            return {
                "task_id": task.id,
                "state": task.status.state,
                "output": task.primary_text(),
            }

        return _call_remote_agent
