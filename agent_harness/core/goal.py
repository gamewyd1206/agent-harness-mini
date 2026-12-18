"""Unattended autonomous Goal Mode (GoalRunner, verifiable cycles, checkpoints, and stores)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, Callable, Protocol, runtime_checkable
import uuid
from weakref import WeakValueDictionary

from .delivery import DeliveryPipeline, OutputSink
from .runner import AgentRunner
from .session import Session, atomic_write_text
from .storage import MemorySessionStore, SessionStore, _RefLock
from .types import CancelToken, RunContext, RunResult, Usage


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class GoalCheckResult:
    """Result returned by a deterministic GoalVerifier after an autonomous cycle."""

    passed: bool
    detail: str = ""
    progress_signature: str = ""


@dataclass
class GoalSpec:
    """Configuration for a long-running unattended GoalRunner execution."""

    objective: str
    goal_id: str = field(default_factory=lambda: f"goal_{uuid.uuid4().hex[:10]}")
    session_id: str | None = None
    max_cycles: int = 20
    max_wall_seconds: float | None = None
    max_cost_usd: float | None = None
    max_total_tokens: int | None = None
    max_stall_cycles: int = 3
    cooldown_s: float = 0.0
    progress_every: int = 1
    done_marker: str = "GOAL_COMPLETE"
    continuation_prompt: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def resolved_session_id(self) -> str:
        return self.session_id or f"{self.goal_id}_sess"

    def to_dict(self) -> dict[str, Any]:
        return {
            "objective": self.objective,
            "goal_id": self.goal_id,
            "session_id": self.session_id,
            "max_cycles": self.max_cycles,
            "max_wall_seconds": self.max_wall_seconds,
            "max_cost_usd": self.max_cost_usd,
            "max_total_tokens": self.max_total_tokens,
            "max_stall_cycles": self.max_stall_cycles,
            "cooldown_s": self.cooldown_s,
            "progress_every": self.progress_every,
            "done_marker": self.done_marker,
            "continuation_prompt": self.continuation_prompt,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GoalSpec":
        return cls(
            objective=data["objective"],
            goal_id=data.get("goal_id") or f"goal_{uuid.uuid4().hex[:10]}",
            session_id=data.get("session_id"),
            max_cycles=int(data.get("max_cycles", 20)),
            max_wall_seconds=data.get("max_wall_seconds"),
            max_cost_usd=data.get("max_cost_usd"),
            max_total_tokens=data.get("max_total_tokens"),
            max_stall_cycles=int(data.get("max_stall_cycles", 3)),
            cooldown_s=float(data.get("cooldown_s", 0.0)),
            progress_every=int(data.get("progress_every", 1)),
            done_marker=str(data.get("done_marker", "GOAL_COMPLETE")),
            continuation_prompt=str(data.get("continuation_prompt", "")),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class CycleRecord:
    """Audit record for a single autonomous GoalRunner work cycle."""

    cycle: int
    run_id: str
    stopped_reason: str
    steps: int
    tokens: int
    cost_usd: float
    verified: bool
    verifier_detail: str = ""
    output_preview: str = ""
    finished_at: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycle": self.cycle,
            "run_id": self.run_id,
            "stopped_reason": self.stopped_reason,
            "steps": self.steps,
            "tokens": self.tokens,
            "cost_usd": self.cost_usd,
            "verified": self.verified,
            "verifier_detail": self.verifier_detail,
            "output_preview": self.output_preview,
            "finished_at": self.finished_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CycleRecord":
        return cls(
            cycle=int(data["cycle"]),
            run_id=str(data.get("run_id", "")),
            stopped_reason=str(data.get("stopped_reason", "")),
            steps=int(data.get("steps", 0)),
            tokens=int(data.get("tokens", 0)),
            cost_usd=float(data.get("cost_usd", 0.0)),
            verified=bool(data.get("verified", False)),
            verifier_detail=str(data.get("verifier_detail", "")),
            output_preview=str(data.get("output_preview", "")),
            finished_at=str(data.get("finished_at") or _utc_now()),
        )


@dataclass
class GoalState:
    """Persistent checkpoint of an unattended Goal execution."""

    goal_id: str
    objective: str
    session_id: str
    tenant_id: str = "default"
    user_id: str = "anonymous"
    status: str = "pending"  # "pending" | "running" | "achieved" | "waiting_approval" | "cancelled" | "stalled" | "budget_exceeded" | "quota_exceeded" | "timeout" | "max_cycles" | "error"
    cycles_completed: int = 0
    stall_cycles: int = 0
    total_steps: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    elapsed_seconds: float = 0.0
    last_output: str = ""
    last_verifier_detail: str = ""
    last_signature: str = ""
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)
    spec: GoalSpec | None = None
    history: list[CycleRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "objective": self.objective,
            "session_id": self.session_id,
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "status": self.status,
            "cycles_completed": self.cycles_completed,
            "stall_cycles": self.stall_cycles,
            "total_steps": self.total_steps,
            "total_tokens": self.total_tokens,
            "total_cost_usd": self.total_cost_usd,
            "elapsed_seconds": self.elapsed_seconds,
            "last_output": self.last_output,
            "last_verifier_detail": self.last_verifier_detail,
            "last_signature": self.last_signature,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "spec": self.spec.to_dict() if self.spec else None,
            "history": [c.to_dict() for c in self.history],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GoalState":
        spec_raw = data.get("spec")
        return cls(
            goal_id=data["goal_id"],
            objective=data["objective"],
            session_id=data["session_id"],
            tenant_id=str(data.get("tenant_id", "default")),
            user_id=str(data.get("user_id", "anonymous")),
            status=str(data.get("status", "pending")),
            cycles_completed=int(data.get("cycles_completed", 0)),
            stall_cycles=int(data.get("stall_cycles", 0)),
            total_steps=int(data.get("total_steps", 0)),
            total_tokens=int(data.get("total_tokens", 0)),
            total_cost_usd=float(data.get("total_cost_usd", 0.0)),
            elapsed_seconds=float(data.get("elapsed_seconds", 0.0)),
            last_output=str(data.get("last_output", "")),
            last_verifier_detail=str(data.get("last_verifier_detail", "")),
            last_signature=str(data.get("last_signature", "")),
            created_at=str(data.get("created_at") or _utc_now()),
            updated_at=str(data.get("updated_at") or _utc_now()),
            spec=GoalSpec.from_dict(spec_raw) if isinstance(spec_raw, dict) else None,
            history=[CycleRecord.from_dict(c) for c in (data.get("history") or [])],
        )


GoalVerifier = Callable[[RunResult, GoalState], GoalCheckResult | tuple[bool, str]]


def done_marker_verifier(marker: str = "GOAL_COMPLETE") -> GoalVerifier:
    """Pass when the agent emits the explicit completion marker in final_output."""

    def _verify(res: RunResult, _state: GoalState) -> GoalCheckResult:
        ok = marker in (res.final_output or "")
        detail = f"Found completion marker '{marker}'." if ok else f"Marker '{marker}' not present yet."
        return GoalCheckResult(passed=ok, detail=detail)

    return _verify


def file_exists_verifier(
    paths: list[str | Path],
    *,
    must_contain: dict[str | Path, str] | None = None,
) -> GoalVerifier:
    """Pass when all target files exist (and optionally contain required substrings)."""
    targets = [Path(p) for p in paths]
    substrings = {Path(k): v for k, v in (must_contain or {}).items()}

    def _verify(_res: RunResult, _state: GoalState) -> GoalCheckResult:
        missing = [str(p) for p in targets if not p.is_file()]
        if missing:
            return GoalCheckResult(passed=False, detail=f"Missing required file(s): {', '.join(missing)}")
        for path, needle in substrings.items():
            if not path.is_file():
                return GoalCheckResult(passed=False, detail=f"Missing file for content check: {path}")
            content = path.read_text(encoding="utf-8", errors="replace")
            if needle not in content:
                return GoalCheckResult(passed=False, detail=f"File '{path}' missing expected content: {needle!r}")
        return GoalCheckResult(passed=True, detail=f"Verified {len(targets)} file(s).")

    return _verify


def command_verifier(
    command: str | list[str],
    *,
    cwd: str | Path = ".",
    timeout_s: float = 60.0,
) -> GoalVerifier:
    """Run a shell/exec command (e.g. test suite) and pass when exit code == 0."""
    work_dir = str(Path(cwd).resolve())

    def _verify(_res: RunResult, _state: GoalState) -> GoalCheckResult:
        try:
            proc = subprocess.run(
                command,
                cwd=work_dir,
                shell=isinstance(command, str),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return GoalCheckResult(passed=False, detail=f"Verification command timed out after {timeout_s}s.")
        output = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        preview = output[-600:] if len(output) > 600 else output
        if proc.returncode == 0:
            return GoalCheckResult(passed=True, detail=f"Command passed (rc=0). {preview}".strip())
        return GoalCheckResult(passed=False, detail=f"Command failed (rc={proc.returncode}): {preview}".strip())

    return _verify


@runtime_checkable
class GoalStore(Protocol):
    """Persistence protocol for autonomous GoalState checkpoints."""

    def save(self, state: GoalState) -> None: ...

    def load(self, goal_id: str) -> GoalState | None: ...

    def list_states(self, *, tenant_id: str | None = None) -> list[GoalState]: ...

    def delete(self, goal_id: str) -> None: ...


class MemoryGoalStore:
    """Thread-safe in-memory GoalStore."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: dict[str, dict[str, Any]] = {}

    def save(self, state: GoalState) -> None:
        snap = state.to_dict()
        with self._lock:
            self._items[state.goal_id] = snap

    def load(self, goal_id: str) -> GoalState | None:
        with self._lock:
            raw = self._items.get(goal_id)
            return GoalState.from_dict(raw) if raw is not None else None

    def list_states(self, *, tenant_id: str | None = None) -> list[GoalState]:
        with self._lock:
            out = [GoalState.from_dict(raw) for raw in self._items.values()]
        if tenant_id is not None:
            out = [s for s in out if s.tenant_id == tenant_id]
        return out

    def delete(self, goal_id: str) -> None:
        with self._lock:
            self._items.pop(goal_id, None)


class FileGoalStore:
    """Atomic per-goal-id store writing <directory>/<goal_id>.goal.json."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._locks_guard = threading.Lock()
        self._goal_locks: WeakValueDictionary[str, _RefLock] = WeakValueDictionary()

    def _lock_for(self, goal_id: str) -> _RefLock:
        with self._locks_guard:
            ref = self._goal_locks.get(goal_id)
            if ref is None:
                ref = _RefLock()
                self._goal_locks[goal_id] = ref
            return ref

    def _path_for(self, goal_id: str) -> Path:
        safe = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in goal_id)
        return self.directory / f"{safe}.goal.json"

    def save(self, state: GoalState) -> None:
        ref = self._lock_for(state.goal_id)
        with ref.lock:
            atomic_write_text(
                self._path_for(state.goal_id),
                json.dumps(state.to_dict(), ensure_ascii=False, indent=2),
            )

    def load(self, goal_id: str) -> GoalState | None:
        ref = self._lock_for(goal_id)
        with ref.lock:
            target = self._path_for(goal_id)
            if not target.is_file():
                return None
            return GoalState.from_dict(json.loads(target.read_text(encoding="utf-8")))

    def list_states(self, *, tenant_id: str | None = None) -> list[GoalState]:
        states: list[GoalState] = []
        for path in sorted(self.directory.glob("*.goal.json")):
            try:
                st = GoalState.from_dict(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                continue
            if tenant_id is None or st.tenant_id == tenant_id:
                states.append(st)
        return states

    def delete(self, goal_id: str) -> None:
        ref = self._lock_for(goal_id)
        with ref.lock:
            target = self._path_for(goal_id)
            if target.is_file():
                target.unlink()


class GoalRunner:
    """Long-running unattended autonomous Goal Mode supervisor with checkpoints, verifiers, and progress push."""

    _TERMINAL_CYCLE_STOPS = frozenset({"waiting_approval", "cancelled", "quota_exceeded", "budget_exceeded"})

    def __init__(
        self,
        runner: AgentRunner,
        *,
        goal_store: GoalStore | None = None,
        session_store: SessionStore | None = None,
        verifier: GoalVerifier | None = None,
        progress_sinks: DeliveryPipeline | list[OutputSink] | None = None,
        on_cycle: Callable[[GoalState, RunResult], None] | None = None,
    ) -> None:
        self.runner = runner
        self.goal_store: GoalStore = goal_store or MemoryGoalStore()
        self.session_store: SessionStore = session_store or runner.session_store or MemorySessionStore()
        self.verifier = verifier
        self.progress_sinks = (
            progress_sinks
            if isinstance(progress_sinks, DeliveryPipeline)
            else (DeliveryPipeline(progress_sinks) if progress_sinks is not None else None)
        )
        self.on_cycle = on_cycle

    @staticmethod
    def _normalize_check(raw: GoalCheckResult | tuple[bool, str]) -> GoalCheckResult:
        if isinstance(raw, GoalCheckResult):
            return raw
        return GoalCheckResult(passed=bool(raw[0]), detail=str(raw[1]))

    @staticmethod
    def _build_cycle_prompt(spec: GoalSpec, state: GoalState, *, next_cycle: int) -> str:
        if next_cycle == 1:
            return (
                f"Autonomous Goal ({spec.goal_id}) — Cycle 1/{spec.max_cycles}\n"
                f"Objective:\n{spec.objective}\n\n"
                f"Work autonomously using available tools. When completely verified and done, include '{spec.done_marker}' in your response."
            )
        if spec.continuation_prompt:
            base = spec.continuation_prompt
        else:
            base = (
                f"Continue autonomous progress toward the objective without repeating finished work.\n"
                f"When fully completed and verified, include '{spec.done_marker}'."
            )
        gap = state.last_verifier_detail or "Previous cycle did not satisfy completion verifier yet."
        return (
            f"[Autonomous Goal Cycle {next_cycle}/{spec.max_cycles}]\n"
            f"Objective: {spec.objective}\n"
            f"Previous verifier feedback: {gap}\n\n"
            f"{base}"
        )

    def _notify_progress(self, state: GoalState, context: RunContext, *, is_final: bool = False) -> None:
        if self.progress_sinks is None:
            return
        tag = "final" if is_final else f"cycle {state.cycles_completed}"
        summary = (
            f"[Goal `{state.goal_id}` | {tag}] status={state.status} | "
            f"cycles={state.cycles_completed} | steps={state.total_steps} | "
            f"tokens={state.total_tokens} | cost=${state.total_cost_usd:.6f}\n"
            f"Objective: {state.objective}\n"
            f"Verifier: {state.last_verifier_detail or '-'}\n\n"
            f"{state.last_output[:1500]}"
        )
        synthetic = RunResult(
            run_id=f"{state.goal_id}_c{state.cycles_completed}",
            branch=self.runner.branch_name,
            provider=self.runner.provider.name,
            final_output=summary,
            steps=state.total_steps,
            stopped_reason=state.status,
            usage=Usage(total_tokens=state.total_tokens),
            cost_usd=state.total_cost_usd,
            context=context,
        )
        self.progress_sinks.deliver(synthetic)

    @staticmethod
    def _limit_breached(spec: GoalSpec, state: GoalState, elapsed: float) -> str | None:
        if spec.max_wall_seconds is not None and elapsed >= spec.max_wall_seconds:
            return "timeout"
        if spec.max_cost_usd is not None and state.total_cost_usd >= spec.max_cost_usd:
            return "budget_exceeded"
        if spec.max_total_tokens is not None and state.total_tokens >= spec.max_total_tokens:
            return "budget_exceeded"
        return None

    def _execute(
        self,
        state: GoalState,
        spec: GoalSpec,
        *,
        context: RunContext | None = None,
        cancel_token: CancelToken | None = None,
        verifier: GoalVerifier | None = None,
        dry_run: bool | None = None,
        pending_approval_decision: tuple[bool, str] | None = None,
    ) -> GoalState:
        run_ctx = context or RunContext(tenant_id=state.tenant_id, user_id=state.user_id)
        active_verifier = verifier or self.verifier or done_marker_verifier(spec.done_marker)
        session = self.session_store.load(state.session_id) or Session(
            session_id=state.session_id,
            branch=self.runner.branch_name,
            tenant_id=run_ctx.tenant_id,
        )

        state.status = "running"
        state.updated_at = _utc_now()
        self.goal_store.save(state)

        mono_start = time.monotonic()
        base_elapsed = state.elapsed_seconds
        approval_pending = pending_approval_decision

        while state.cycles_completed < spec.max_cycles:
            if cancel_token is not None and cancel_token.cancelled:
                state.status = "cancelled"
                state.elapsed_seconds = base_elapsed + (time.monotonic() - mono_start)
                state.updated_at = _utc_now()
                self.goal_store.save(state)
                self._notify_progress(state, run_ctx, is_final=True)
                return state

            breach = self._limit_breached(spec, state, base_elapsed + (time.monotonic() - mono_start))
            if breach is not None:
                state.status = breach
                state.elapsed_seconds = base_elapsed + (time.monotonic() - mono_start)
                state.updated_at = _utc_now()
                self.goal_store.save(state)
                self._notify_progress(state, run_ctx, is_final=True)
                return state

            next_cycle = state.cycles_completed + 1
            if approval_pending is not None and session.pending_approval is not None:
                approved, note = approval_pending
                approval_pending = None
                res = self.runner.resume(
                    session,
                    approved=approved,
                    approver_note=note,
                    context=run_ctx,
                    cancel_token=cancel_token,
                    dry_run=dry_run,
                )
            else:
                approval_pending = None
                prompt = self._build_cycle_prompt(spec, state, next_cycle=next_cycle)
                res = self.runner.run(
                    prompt,
                    session=session,
                    context=run_ctx,
                    cancel_token=cancel_token,
                    dry_run=dry_run,
                )

            self.session_store.save(session)

            now_elapsed = base_elapsed + (time.monotonic() - mono_start)
            state.cycles_completed += 1
            state.total_steps += res.steps
            state.total_tokens += res.usage.total_tokens
            state.total_cost_usd += res.cost_usd
            state.elapsed_seconds = now_elapsed
            state.last_output = res.final_output
            state.updated_at = _utc_now()

            if res.stopped_reason in self._TERMINAL_CYCLE_STOPS:
                state.last_verifier_detail = res.final_output
                state.history.append(
                    CycleRecord(
                        cycle=next_cycle,
                        run_id=res.run_id,
                        stopped_reason=res.stopped_reason,
                        steps=res.steps,
                        tokens=res.usage.total_tokens,
                        cost_usd=res.cost_usd,
                        verified=False,
                        verifier_detail=res.final_output[:300],
                        output_preview=res.final_output[:300],
                    )
                )
                state.status = res.stopped_reason
                self.goal_store.save(state)
                if self.on_cycle is not None:
                    self.on_cycle(state, res)
                self._notify_progress(state, run_ctx, is_final=True)
                return state

            if res.stopped_reason == "error":
                state.stall_cycles += 1
                state.last_verifier_detail = res.final_output
                state.history.append(
                    CycleRecord(
                        cycle=next_cycle,
                        run_id=res.run_id,
                        stopped_reason="error",
                        steps=res.steps,
                        tokens=res.usage.total_tokens,
                        cost_usd=res.cost_usd,
                        verified=False,
                        verifier_detail=res.final_output[:300],
                        output_preview=res.final_output[:300],
                    )
                )
                if spec.max_stall_cycles > 0 and state.stall_cycles >= spec.max_stall_cycles:
                    state.status = "error"
                    self.goal_store.save(state)
                    if self.on_cycle is not None:
                        self.on_cycle(state, res)
                    self._notify_progress(state, run_ctx, is_final=True)
                    return state
                self.goal_store.save(state)
                if self.on_cycle is not None:
                    self.on_cycle(state, res)
            else:
                chk = self._normalize_check(active_verifier(res, state))
                state.last_verifier_detail = chk.detail
                state.history.append(
                    CycleRecord(
                        cycle=next_cycle,
                        run_id=res.run_id,
                        stopped_reason=res.stopped_reason,
                        steps=res.steps,
                        tokens=res.usage.total_tokens,
                        cost_usd=res.cost_usd,
                        verified=chk.passed,
                        verifier_detail=chk.detail[:300],
                        output_preview=res.final_output[:300],
                    )
                )
                if chk.passed:
                    state.stall_cycles = 0
                    state.status = "achieved"
                    self.goal_store.save(state)
                    if self.on_cycle is not None:
                        self.on_cycle(state, res)
                    self._notify_progress(state, run_ctx, is_final=True)
                    return state

                sig = chk.progress_signature or hashlib.sha256(
                    f"{res.stopped_reason}|{res.final_output}|{chk.detail}".encode("utf-8")
                ).hexdigest()[:16]
                if sig == state.last_signature or res.stopped_reason == "loop_detected":
                    state.stall_cycles += 1
                else:
                    state.stall_cycles = 0
                state.last_signature = sig
                self.goal_store.save(state)
                if self.on_cycle is not None:
                    self.on_cycle(state, res)

                if spec.max_stall_cycles > 0 and state.stall_cycles >= spec.max_stall_cycles:
                    state.status = "stalled"
                    self.goal_store.save(state)
                    self._notify_progress(state, run_ctx, is_final=True)
                    return state

            breach = self._limit_breached(spec, state, base_elapsed + (time.monotonic() - mono_start))
            if breach is not None:
                state.status = breach
                self.goal_store.save(state)
                self._notify_progress(state, run_ctx, is_final=True)
                return state

            if cancel_token is not None and cancel_token.cancelled:
                state.status = "cancelled"
                self.goal_store.save(state)
                self._notify_progress(state, run_ctx, is_final=True)
                return state

            if spec.progress_every > 0 and state.cycles_completed % spec.progress_every == 0:
                self._notify_progress(state, run_ctx, is_final=False)

            if state.cycles_completed < spec.max_cycles and spec.cooldown_s > 0:
                if cancel_token is not None:
                    cancel_token.wait(spec.cooldown_s)
                else:
                    time.sleep(spec.cooldown_s)

        state.status = "max_cycles"
        state.elapsed_seconds = base_elapsed + (time.monotonic() - mono_start)
        state.updated_at = _utc_now()
        self.goal_store.save(state)
        self._notify_progress(state, run_ctx, is_final=True)
        return state

    def run(
        self,
        spec: GoalSpec,
        *,
        context: RunContext | None = None,
        cancel_token: CancelToken | None = None,
        verifier: GoalVerifier | None = None,
        dry_run: bool | None = None,
    ) -> GoalState:
        run_ctx = context or RunContext()
        state = GoalState(
            goal_id=spec.goal_id,
            objective=spec.objective,
            session_id=spec.resolved_session_id(),
            tenant_id=run_ctx.tenant_id,
            user_id=run_ctx.user_id,
            status="pending",
            spec=spec,
        )
        return self._execute(
            state,
            spec,
            context=run_ctx,
            cancel_token=cancel_token,
            verifier=verifier,
            dry_run=dry_run,
        )

    def resume(
        self,
        goal_id: str,
        *,
        approved: bool | None = None,
        approver_note: str = "",
        extra_cycles: int = 0,
        context: RunContext | None = None,
        cancel_token: CancelToken | None = None,
        verifier: GoalVerifier | None = None,
        dry_run: bool | None = None,
    ) -> GoalState:
        state = self.goal_store.load(goal_id)
        if state is None:
            raise KeyError(f"Goal '{goal_id}' not found.")
        if state.status == "achieved":
            return state
        if state.status == "waiting_approval" and approved is None:
            raise ValueError(f"Goal '{goal_id}' is waiting_approval; pass approved=True or approved=False.")

        spec = state.spec or GoalSpec(goal_id=state.goal_id, objective=state.objective, session_id=state.session_id)
        if extra_cycles > 0:
            spec.max_cycles = max(spec.max_cycles, state.cycles_completed + extra_cycles)
        state.spec = spec
        state.stall_cycles = 0

        run_ctx = context or RunContext(tenant_id=state.tenant_id, user_id=state.user_id)
        decision = (approved, approver_note) if approved is not None else None
        return self._execute(
            state,
            spec,
            context=run_ctx,
            cancel_token=cancel_token,
            verifier=verifier,
            dry_run=dry_run,
            pending_approval_decision=decision,
        )

    async def arun(self, spec: GoalSpec, **kwargs: Any) -> GoalState:
        return await asyncio.to_thread(self.run, spec, **kwargs)

    async def aresume(self, goal_id: str, **kwargs: Any) -> GoalState:
        return await asyncio.to_thread(self.resume, goal_id, **kwargs)
