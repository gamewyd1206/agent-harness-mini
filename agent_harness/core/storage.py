"""Pluggable SessionStore and TraceSink protocols with Memory and File implementations."""

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
import threading
from typing import Annotated, Any, Protocol, runtime_checkable
import uuid
from weakref import WeakValueDictionary

from .session import Session, atomic_write_text
from .tools import ToolSpec, tool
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


class _RefLock:
    __slots__ = ("lock", "__weakref__")

    def __init__(self) -> None:
        self.lock = threading.Lock()


class FileSessionStore:
    """Thread-safe per-session-id store writing <directory>/<session_id>.session.jsonl atomically."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._locks_guard = threading.Lock()
        self._session_locks: WeakValueDictionary[str, _RefLock] = WeakValueDictionary()

    def _lock_for(self, session_id: str) -> _RefLock:
        with self._locks_guard:
            ref = self._session_locks.get(session_id)
            if ref is None:
                ref = _RefLock()
                self._session_locks[session_id] = ref
            return ref

    def _path_for(self, session_id: str) -> Path:
        safe_id = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in session_id)
        return self.directory / f"{safe_id}.session.jsonl"

    def save(self, session: Session) -> None:
        ref = self._lock_for(session.session_id)
        with ref.lock:
            session.save(self._path_for(session.session_id))

    def load(self, session_id: str) -> Session | None:
        ref = self._lock_for(session_id)
        with ref.lock:
            target = self._path_for(session_id)
            if not target.is_file():
                return None
            return Session.load(target)

    def delete(self, session_id: str) -> None:
        ref = self._lock_for(session_id)
        with ref.lock:
            target = self._path_for(session_id)
            if target.is_file():
                target.unlink()


@runtime_checkable
class TraceSink(Protocol):
    """Structured telemetry sink protocol (JSONL, OTel, DB, etc.)."""

    def emit(self, run_id: str, event_type: str, payload: dict[str, Any]) -> None: ...


class MemoryTraceSink:
    """Thread-safe bounded in-memory TraceSink storing structured events by run_id."""

    def __init__(self, *, max_runs: int | None = 1000) -> None:
        self.max_runs = max(1, max_runs) if max_runs is not None else None
        self._lock = threading.Lock()
        self._events: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()

    def emit(self, run_id: str, event_type: str, payload: dict[str, Any]) -> None:
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": event_type,
            "payload": dict(payload),
        }
        with self._lock:
            bucket = self._events.get(run_id)
            if bucket is None:
                bucket = []
                self._events[run_id] = bucket
            else:
                self._events.move_to_end(run_id)
            bucket.append(entry)
            if self.max_runs is not None:
                while len(self._events) > self.max_runs:
                    self._events.popitem(last=False)

    def events(self, run_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._events.get(run_id, []))


class FileTraceSink:
    """Default JSONL file TraceSink backed by LRU-bounded TraceRecorder cache."""

    def __init__(self, trace_dir: str | Path, *, max_cached_recorders: int = 256) -> None:
        self.trace_dir = Path(trace_dir)
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.max_cached_recorders = max(1, max_cached_recorders)
        self._lock = threading.Lock()
        self._recorders: OrderedDict[str, TraceRecorder] = OrderedDict()

    def _get_recorder(self, run_id: str) -> TraceRecorder:
        with self._lock:
            rec = self._recorders.get(run_id)
            if rec is not None:
                self._recorders.move_to_end(run_id)
                return rec
            rec = TraceRecorder(self.trace_dir, run_id)
            self._recorders[run_id] = rec
            while len(self._recorders) > self.max_cached_recorders:
                self._recorders.popitem(last=False)
            return rec

    def emit(self, run_id: str, event_type: str, payload: dict[str, Any]) -> None:
        self._get_recorder(run_id).record(event_type, payload)

    def path_for(self, run_id: str) -> str:
        return str(self.trace_dir / f"{run_id}.jsonl")


@runtime_checkable
class ArtifactStore(Protocol):
    """Stores oversized tool outputs or generated artifacts outside the LLM context window."""

    def put(self, name: str, content: str, *, tenant_id: str = "default") -> str: ...

    def get(self, artifact_id: str) -> str | None: ...


class MemoryArtifactStore:
    """Thread-safe in-memory ArtifactStore."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: dict[str, str] = {}

    def put(self, name: str, content: str, *, tenant_id: str = "default") -> str:
        safe_name = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in name)[:32] or "artifact"
        artifact_id = f"{safe_name}_{uuid.uuid4().hex[:8]}"
        with self._lock:
            self._items[artifact_id] = content
        return artifact_id

    def get(self, artifact_id: str) -> str | None:
        with self._lock:
            return self._items.get(artifact_id)


class FileArtifactStore:
    """Persists artifacts as UTF-8 text files in a directory."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path_for(self, artifact_id: str) -> Path:
        safe_id = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in artifact_id)
        return self.directory / f"{safe_id}.txt"

    def put(self, name: str, content: str, *, tenant_id: str = "default") -> str:
        safe_name = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in name)[:32] or "artifact"
        safe_tenant = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in tenant_id)[:16] or "default"
        artifact_id = f"{safe_tenant}_{safe_name}_{uuid.uuid4().hex[:8]}"
        atomic_write_text(self._path_for(artifact_id), content)
        return artifact_id

    def get(self, artifact_id: str) -> str | None:
        target = self._path_for(artifact_id)
        if not target.is_file():
            return None
        return target.read_text(encoding="utf-8")


def create_artifact_read_tool(store: ArtifactStore, tool_name: str = "read_artifact") -> ToolSpec:
    """Build a read-only tool allowing the agent to inspect slices of stored artifacts."""

    @tool(
        name=tool_name,
        description="Read a character slice from a stored artifact by artifact_id.",
    )
    def read_artifact(
        artifact_id: Annotated[str, "Artifact identifier returned when an output was offloaded"],
        offset: Annotated[int, "0-based character offset"] = 0,
        max_chars: Annotated[int, "Maximum characters to return"] = 4000,
    ) -> str:
        content = store.get(artifact_id)
        if content is None:
            raise FileNotFoundError(f"Artifact not found: {artifact_id}")
        start = max(0, offset)
        return content[start : start + max(1, max_chars)]

    return read_artifact
