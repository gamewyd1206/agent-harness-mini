"""Pluggable SessionStore and TraceSink protocols with Memory and File implementations."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import threading
from typing import Any, Protocol, runtime_checkable

from .session import Session
from .trace import TraceRecorder
from .types import Message, PendingApproval


@runtime_checkable
class SessionStore(Protocol):
    """Persistence protocol for multi-turn / pause-resume sessions."""

    def save(self, session: Session) -> None: ...

    def load(self, session_id: str) -> Session | None: ...

    def delete(self, session_id: str) -> None: ...


class MemorySessionStore:
    """Thread-safe in-memory SessionStore for tests and stateless worker embedding."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: dict[str, dict[str, Any]] = {}

    def save(self, session: Session) -> None:
        snapshot = {
            "session_id": session.session_id,
            "branch": session.branch,
            "tenant_id": session.tenant_id,
            "messages": [m.to_dict() for m in session.history()],
            "pending_approval": session.pending_approval.to_dict() if session.pending_approval else None,
        }
        with self._lock:
            self._items[session.session_id] = snapshot

    def load(self, session_id: str) -> Session | None:
        with self._lock:
            raw = self._items.get(session_id)
            if raw is None:
                return None
            pending = PendingApproval.from_dict(raw["pending_approval"]) if raw["pending_approval"] else None
            return Session(
                session_id=raw["session_id"],
                branch=raw["branch"],
                tenant_id=raw["tenant_id"],
                messages=[Message.from_dict(m) for m in raw["messages"]],
                pending_approval=pending,
            )

    def delete(self, session_id: str) -> None:
        with self._lock:
            self._items.pop(session_id, None)


class FileSessionStore:
    """Stores each Session as <directory>/<session_id>.session.jsonl."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path_for(self, session_id: str) -> Path:
        safe_id = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in session_id)
        return self.directory / f"{safe_id}.session.jsonl"

    def save(self, session: Session) -> None:
        session.save(self._path_for(session.session_id))

    def load(self, session_id: str) -> Session | None:
        target = self._path_for(session_id)
        if not target.is_file():
            return None
        return Session.load(target)

    def delete(self, session_id: str) -> None:
        target = self._path_for(session_id)
        if target.is_file():
            target.unlink()


@runtime_checkable
class TraceSink(Protocol):
    """Structured telemetry sink protocol (JSONL, OTel, DB, etc.)."""

    def emit(self, run_id: str, event_type: str, payload: dict[str, Any]) -> None: ...


class MemoryTraceSink:
    """Thread-safe in-memory TraceSink storing structured events by run_id."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: dict[str, list[dict[str, Any]]] = {}

    def emit(self, run_id: str, event_type: str, payload: dict[str, Any]) -> None:
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": event_type,
            "payload": dict(payload),
        }
        with self._lock:
            self._events.setdefault(run_id, []).append(entry)

    def events(self, run_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._events.get(run_id, []))


class FileTraceSink:
    """Default JSONL file TraceSink backed by TraceRecorder."""

    def __init__(self, trace_dir: str | Path) -> None:
        self.trace_dir = Path(trace_dir)
        self._lock = threading.Lock()
        self._recorders: dict[str, TraceRecorder] = {}

    def _get_recorder(self, run_id: str) -> TraceRecorder:
        with self._lock:
            rec = self._recorders.get(run_id)
            if rec is None:
                rec = TraceRecorder(self.trace_dir, run_id)
                self._recorders[run_id] = rec
            return rec

    def emit(self, run_id: str, event_type: str, payload: dict[str, Any]) -> None:
        self._get_recorder(run_id).record(event_type, payload)

    def path_for(self, run_id: str) -> str:
        return str(self.trace_dir / f"{run_id}.jsonl")
