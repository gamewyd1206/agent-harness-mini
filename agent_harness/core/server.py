"""Zero-dependency HTTP microservice wrapper (REST + SSE + Goals + A2A + A2UI + Ops)."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import threading
from typing import Any, Callable, Iterator
from urllib import parse as urllib_parse

from .a2a import A2AServerAdapter
from .a2ui import A2UIUserAction, render_goal_surface, render_result_surface
from .goal import GoalRunner, GoalSpec, GoalState, GoalStore, MemoryGoalStore
from .runner import AgentRunner
from .session import Session
from .storage import MemorySessionStore
from .types import Attachment, CancelToken, Event, RunContext, RunResult


class _PayloadTooLargeError(ValueError):
    pass


def _receipt_dict(r: Any) -> dict[str, Any]:
    return {"sink": r.sink_name, "ok": r.ok, "skipped": r.skipped, "target": r.target, "detail": r.detail}


def _result_to_dict(res: RunResult) -> dict[str, Any]:
    return {
        "run_id": res.run_id,
        "branch": res.branch,
        "provider": res.provider,
        "final_output": res.final_output,
        "parsed_output": res.parsed_output,
        "steps": res.steps,
        "stopped_reason": res.stopped_reason,
        "finish_reason": res.finish_reason,
        "truncated": res.truncated,
        "total_tokens": res.usage.total_tokens,
        "cost_usd": res.cost_usd,
        "trace_path": res.trace_path,
        "pending_approval": res.pending_approval.to_dict() if res.pending_approval else None,
        "deliveries": [_receipt_dict(d) for d in res.deliveries],
        "context": res.context.to_dict() if res.context else None,
    }


def _event_to_dict(ev: Event) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for k, v in ev.data.items():
        if k == "result" and isinstance(v, RunResult):
            data[k] = _result_to_dict(v)
        elif k == "pending_approval" and hasattr(v, "to_dict"):
            data[k] = v.to_dict()
        elif k == "receipts" and isinstance(v, list):
            data[k] = [_receipt_dict(r) for r in v]
        else:
            data[k] = v
    return {"type": ev.type, "step": ev.step, "data": data}


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class HarnessHTTPServer:
    """Production HTTP microservice exposing REST, SSE, Goals, A2A, A2UI, and Ops endpoints."""

    def __init__(
        self,
        runner: AgentRunner,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        api_key: str | None = None,
        max_body_bytes: int = 2 * 1024 * 1024,
        max_concurrent_runs: int = 32,
        request_timeout_s: float = 60.0,
        goal_store: GoalStore | None = None,
        a2a_adapter: A2AServerAdapter | None = None,
    ) -> None:
        self.runner = runner
        self.host = host
        self.port = port
        self.api_key = api_key
        self.max_body_bytes = max(1, int(max_body_bytes))
        self.max_concurrent_runs = max(1, int(max_concurrent_runs))
        self.request_timeout_s = max(1.0, float(request_timeout_s))
        self.goal_store: GoalStore = goal_store or MemoryGoalStore()
        self._goal_session_store = runner.session_store or MemorySessionStore()
        self.a2a_adapter: A2AServerAdapter = a2a_adapter or A2AServerAdapter(
            runner, session_store=self._goal_session_store, base_url=f"http://{host}:{port}"
        )
        self._goals_lock = threading.Lock()
        self._active_goals: dict[str, tuple[threading.Thread, CancelToken]] = {}
        self._concurrency_sem = threading.BoundedSemaphore(self.max_concurrent_runs)
        self._server: _ReusableThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

        self._metrics_lock = threading.Lock()
        self._runs_total = 0
        self._runs_by_reason: dict[str, int] = {}
        self._tokens_total = 0
        self._cost_usd_total = 0.0
        self._errors_total = 0
        self._rejected_concurrency_total = 0

    def _record_result_metrics(self, res: RunResult) -> None:
        with self._metrics_lock:
            self._runs_total += 1
            self._runs_by_reason[res.stopped_reason] = self._runs_by_reason.get(res.stopped_reason, 0) + 1
            self._tokens_total += res.usage.total_tokens
            self._cost_usd_total += res.cost_usd
            if res.stopped_reason == "error":
                self._errors_total += 1

    def _record_error_metric(self) -> None:
        with self._metrics_lock:
            self._errors_total += 1

    def _record_concurrency_rejection(self) -> None:
        with self._metrics_lock:
            self._rejected_concurrency_total += 1

    def render_prometheus_metrics(self) -> str:
        dlq_store = self.runner.output_sinks.dead_letter_store if self.runner.output_sinks else None
        dlq_pending = len(dlq_store.list_entries()) if dlq_store else 0
        with self._goals_lock:
            active_goals = len(self._active_goals)
        with self._metrics_lock:
            lines = [
                "# TYPE agent_harness_runs_total counter",
                f"agent_harness_runs_total {self._runs_total}",
                "# TYPE agent_harness_runs_by_reason counter",
                *[
                    f'agent_harness_runs_by_reason{{reason="{r.replace(chr(34), chr(92) + chr(34))}"}} {c}'
                    for r, c in sorted(self._runs_by_reason.items())
                ],
                "# TYPE agent_harness_tokens_total counter",
                f"agent_harness_tokens_total {self._tokens_total}",
                "# TYPE agent_harness_cost_usd_total counter",
                f"agent_harness_cost_usd_total {self._cost_usd_total:.6f}",
                "# TYPE agent_harness_errors_total counter",
                f"agent_harness_errors_total {self._errors_total}",
                "# TYPE agent_harness_rejected_concurrency_total counter",
                f"agent_harness_rejected_concurrency_total {self._rejected_concurrency_total}",
                "# TYPE agent_harness_dlq_pending gauge",
                f"agent_harness_dlq_pending {dlq_pending}",
                "# TYPE agent_harness_goals_active gauge",
                f"agent_harness_goals_active {active_goals}",
            ]
        return "\n".join(lines) + "\n"

    def _make_handler(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = parent.request_timeout_s

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _req_id(self) -> str:
                return (self.headers.get("X-Request-ID") or "").strip()[:128]

            def _send_bytes(
                self, status: int, content_type: str, body: bytes, extra_headers: dict[str, str] | None = None
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                for hk, hv in (extra_headers or {}).items():
                    self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(body)

            def _reply(
                self, status: int, payload: dict[str, Any], req_id: str = "", extra: dict[str, str] | None = None
            ) -> None:
                headers = dict(extra or {})
                if req_id:
                    headers.setdefault("X-Request-ID", req_id)
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self._send_bytes(status, "application/json; charset=utf-8", body, headers or None)

            def _err(self, status: int, msg: str, req_id: str = "", extra: dict[str, str] | None = None) -> None:
                self._reply(status, {"error": msg}, req_id, extra)

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length") or "0")
                if length < 0:
                    raise ValueError("negative Content-Length header")
                if length > parent.max_body_bytes:
                    raise _PayloadTooLargeError(f"payload exceeds max_body_bytes ({parent.max_body_bytes})")
                data = json.loads((self.rfile.read(length) if length > 0 else b"{}").decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("JSON body must be an object.")
                return data

            def _authorized(self) -> bool:
                if not parent.api_key:
                    return True
                auth = self.headers.get("Authorization") or ""
                bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
                candidate = bearer or (self.headers.get("X-API-Key") or "").strip()
                return bool(candidate) and hmac.compare_digest(candidate, parent.api_key)

            def _tenant_from_request(self, body: dict[str, Any] | None = None) -> str:
                if isinstance(body, dict) and isinstance(body.get("context"), dict) and body["context"].get("tenant_id"):
                    return str(body["context"]["tenant_id"])
                if (hdr := (self.headers.get("X-Tenant-ID") or "").strip()):
                    return hdr
                qs = urllib_parse.parse_qs(urllib_parse.urlsplit(self.path).query)
                return qs["tenant_id"][0] if qs.get("tenant_id") else "default"

            def _build_context(self, body: dict[str, Any], req_id: str, *, use_header_tenant: bool = False) -> RunContext | None:
                ctx_raw = body.get("context")
                if isinstance(ctx_raw, dict):
                    data = dict(ctx_raw)
                    if req_id and not data.get("trace_id"):
                        data["trace_id"] = req_id
                    return RunContext.from_dict(data)
                tenant = (self.headers.get("X-Tenant-ID") or "").strip() if use_header_tenant else ""
                if tenant or req_id:
                    return RunContext(tenant_id=tenant or "default", **({"trace_id": req_id} if req_id else {}))
                return None

            def _load_goal_checked(self, goal_id: str, tenant: str, req_id: str) -> GoalState | None:
                state = parent.goal_store.load(goal_id) if goal_id else None
                if state is None:
                    self._err(HTTPStatus.NOT_FOUND, f"goal '{goal_id}' not found", req_id)
                    return None
                if state.tenant_id != tenant:
                    self._err(HTTPStatus.FORBIDDEN, "forbidden: goal belongs to another tenant", req_id)
                    return None
                return state

            def _load_session_checked(
                self, session_id: str, tenant: str, req_id: str, *, require_pending: bool = True
            ) -> Session | None:
                store = parent.runner.session_store or parent._goal_session_store
                if parent.runner.session_store is None and require_pending and store.load(session_id) is None:
                    self._err(HTTPStatus.BAD_REQUEST, "runner has no session_store configured", req_id)
                    return None
                session = store.load(session_id)
                if session is None:
                    self._err(HTTPStatus.NOT_FOUND, f"session '{session_id}' not found", req_id)
                    return None
                if session.tenant_id != tenant:
                    self._err(HTTPStatus.FORBIDDEN, "forbidden: session belongs to another tenant", req_id)
                    return None
                if require_pending and session.pending_approval is None:
                    self._err(HTTPStatus.BAD_REQUEST, f"session '{session_id}' has no pending approval", req_id)
                    return None
                return session

            def _cancel_goal_state(self, goal_id: str, state: GoalState, reason: str) -> None:
                with parent._goals_lock:
                    active = parent._active_goals.get(goal_id)
                if active is not None:
                    active[1].cancel(reason)
                elif state.status == "running":
                    state.status = "cancelled"
                    parent.goal_store.save(state)

            def _run_with_slot(self, req_id: str, fn: Callable[[], RunResult]) -> RunResult | None:
                if not parent._concurrency_sem.acquire(blocking=False):
                    parent._record_concurrency_rejection()
                    self._err(HTTPStatus.TOO_MANY_REQUESTS, "too many concurrent runs; retry shortly", req_id, {"Retry-After": "1"})
                    return None
                try:
                    res = fn()
                except Exception as exc:
                    parent._record_error_metric()
                    self._err(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(exc).__name__}: {exc}", req_id)
                    return None
                finally:
                    parent._concurrency_sem.release()
                parent._record_result_metrics(res)
                return res

            def _stream_sse(self, frames: Iterator[bytes], req_id: str = "", on_error: Callable[[Exception], bytes] | None = None) -> None:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                if req_id:
                    self.send_header("X-Request-ID", req_id)
                self.end_headers()
                try:
                    for frame in frames:
                        try:
                            self.wfile.write(frame)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            break
                except Exception as exc:
                    parent._record_error_metric()
                    err_frame = on_error(exc) if on_error else f"event: error\ndata: {json.dumps({'error': f'{type(exc).__name__}: {exc}'})}\n\n".encode("utf-8")
                    try:
                        self.wfile.write(err_frame)
                        self.wfile.flush()
                    except OSError:
                        pass
                self.close_connection = True

            def _launch_goal_worker(self, goal_id: str, ctx: RunContext | None, **kwargs: Any) -> bool:
                token = CancelToken()
                gr = GoalRunner(parent.runner, goal_store=parent.goal_store, session_store=parent._goal_session_store, progress_sinks=parent.runner.output_sinks)

                def _run() -> None:
                    try:
                        gr.resume(goal_id, context=ctx, cancel_token=token, **kwargs)
                    except Exception:
                        parent._record_error_metric()
                        cur = parent.goal_store.load(goal_id)
                        if cur is not None and cur.status == "running":
                            cur.status = "error"
                            parent.goal_store.save(cur)
                    finally:
                        with parent._goals_lock:
                            parent._active_goals.pop(goal_id, None)

                worker = threading.Thread(target=_run, daemon=True)
                with parent._goals_lock:
                    if goal_id in parent._active_goals:
                        return False
                    parent._active_goals[goal_id] = (worker, token)
                worker.start()
                return True

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                req_id = self._req_id()
                if path in {"/.well-known/agent-card.json", "/.well-known/agent.json"}:
                    host_hdr = (self.headers.get("Host") or "").strip()
                    card = parent.a2a_adapter.agent_card(base_url=f"http://{host_hdr}" if host_hdr else None)
                    return self._reply(HTTPStatus.OK, card.to_dict(), req_id)
                if path == "/healthz":
                    from .. import __version__

                    return self._reply(HTTPStatus.OK, {"status": "ok", "version": __version__, "branch": parent.runner.branch_name})
                if path == "/metrics":
                    return self._send_bytes(HTTPStatus.OK, "text/plain; version=0.0.4; charset=utf-8", parent.render_prometheus_metrics().encode("utf-8"))
                if path.startswith("/v1/"):
                    if not self._authorized():
                        return self._err(HTTPStatus.UNAUTHORIZED, "unauthorized", req_id)
                    if path == "/v1/goals":
                        states = parent.goal_store.list_states(tenant_id=self._tenant_from_request())
                        return self._reply(HTTPStatus.OK, {"goals": [s.to_dict() for s in states]}, req_id)
                    if path.startswith("/v1/goals/"):
                        goal_id = urllib_parse.unquote(path[len("/v1/goals/") :]).strip("/")
                        if not goal_id or "/" in goal_id:
                            return self._err(HTTPStatus.BAD_REQUEST, "valid goal_id is required", req_id)
                        state = self._load_goal_checked(goal_id, self._tenant_from_request(), req_id)
                        if state is None:
                            return
                        qs = urllib_parse.parse_qs(urllib_parse.urlsplit(self.path).query)
                        payload = {"goal": state.to_dict(), "messages": render_goal_surface(state)} if (qs.get("format") or [""])[0].lower() == "a2ui" else state.to_dict()
                        return self._reply(HTTPStatus.OK, payload, req_id)
                    if path.startswith("/v1/quotas/"):
                        tenant_id = urllib_parse.unquote(path[len("/v1/quotas/") :]).strip("/")
                        if not tenant_id:
                            return self._err(HTTPStatus.BAD_REQUEST, "tenant_id is required")
                        if parent.runner.quota_manager is None:
                            return self._err(HTTPStatus.BAD_REQUEST, "runner has no quota_manager configured")
                        return self._reply(HTTPStatus.OK, parent.runner.quota_manager.snapshot(tenant_id))
                self._err(HTTPStatus.NOT_FOUND, "not found")

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                req_id = self._req_id()
                if (path.startswith("/v1/") or path in {"/a2a", "/a2a/v1"}) and not self._authorized():
                    return self._err(HTTPStatus.UNAUTHORIZED, "unauthorized", req_id)
                try:
                    body = self._read_json()
                except _PayloadTooLargeError as exc:
                    return self._err(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, str(exc), req_id)
                except Exception as exc:
                    return self._err(HTTPStatus.BAD_REQUEST, f"invalid JSON: {exc}", req_id)

                if path in {"/a2a", "/a2a/v1"}:
                    return self._handle_a2a(body, req_id)
                if path == "/v1/a2ui/action":
                    return self._handle_a2ui_action(body, req_id)
                if path == "/v1/dlq/retry":
                    pipeline = parent.runner.output_sinks
                    if pipeline is None or pipeline.dead_letter_store is None:
                        return self._err(HTTPStatus.BAD_REQUEST, "runner has no dead_letter_store configured", req_id)
                    try:
                        receipts = pipeline.retry_dead_letters()
                    except Exception as exc:
                        parent._record_error_metric()
                        return self._err(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(exc).__name__}: {exc}", req_id)
                    return self._reply(HTTPStatus.OK, {"replayed": len(receipts), "receipts": [_receipt_dict(r) for r in receipts]}, req_id)
                if path in {"/v1/runs", "/v1/runs/stream"}:
                    return self._handle_runs(path, body, req_id)
                if path == "/v1/goals":
                    return self._handle_goal_start(body, req_id)
                if path.startswith("/v1/goals/") and path.endswith("/cancel"):
                    return self._handle_goal_cancel(path, body, req_id)
                if path.startswith("/v1/goals/") and path.endswith("/resume"):
                    return self._handle_goal_resume(path, body, req_id)
                if path.startswith("/v1/sessions/") and path.endswith("/resume"):
                    return self._handle_session_resume(path, body, req_id)
                self._err(HTTPStatus.NOT_FOUND, "not found", req_id)

            def _handle_runs(self, path: str, body: dict[str, Any], req_id: str) -> None:
                prompt = body.get("prompt")
                if not isinstance(prompt, str) or not prompt:
                    return self._err(HTTPStatus.BAD_REQUEST, "field 'prompt' is required", req_id)
                ctx = self._build_context(body, req_id)
                tenant = ctx.tenant_id if ctx else "default"
                atts = [Attachment.from_dict(a) for a in (body.get("attachments") or []) if isinstance(a, dict)]
                schema = body.get("response_schema") if isinstance(body.get("response_schema"), dict) else None
                dry_run = body.get("dry_run") if isinstance(body.get("dry_run"), bool) else None

                session: Session | None = None
                if isinstance(sid := body.get("session_id"), str) and sid:
                    loaded = parent.runner.session_store.load(sid) if parent.runner.session_store else None
                    if loaded is not None and loaded.tenant_id != tenant:
                        return self._err(HTTPStatus.FORBIDDEN, "forbidden: session belongs to another tenant", req_id)
                    session = loaded or Session(session_id=sid, branch=parent.runner.branch_name, tenant_id=tenant)

                if path == "/v1/runs":
                    res = self._run_with_slot(req_id, lambda: parent.runner.run(prompt, attachments=atts or None, session=session, context=ctx, response_schema=schema, dry_run=dry_run))
                    if res is not None:
                        self._reply(HTTPStatus.OK, _result_to_dict(res), req_id or (res.context.trace_id if res.context else ""))
                    return

                if not parent._concurrency_sem.acquire(blocking=False):
                    parent._record_concurrency_rejection()
                    return self._err(HTTPStatus.TOO_MANY_REQUESTS, "too many concurrent runs; retry shortly", req_id, {"Retry-After": "1"})
                cancel_token = CancelToken()

                def _gen() -> Iterator[bytes]:
                    try:
                        for ev in parent.runner.run_stream(prompt, attachments=atts or None, session=session, context=ctx, cancel_token=cancel_token, response_schema=schema, dry_run=dry_run, stream_tokens=True):
                            if ev.type == "run_end" and isinstance(ev.data.get("result"), RunResult):
                                parent._record_result_metrics(ev.data["result"])
                            yield f"event: {ev.type}\ndata: {json.dumps(_event_to_dict(ev), ensure_ascii=False)}\n\n".encode("utf-8")
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        cancel_token.cancel("client disconnected")
                        raise
                    finally:
                        parent._concurrency_sem.release()

                self._stream_sse(_gen(), req_id or (ctx.trace_id if ctx else ""))

            def _handle_session_resume(self, path: str, body: dict[str, Any], req_id: str) -> None:
                parts = path.strip("/").split("/")
                if len(parts) != 4:
                    return self._err(HTTPStatus.NOT_FOUND, "invalid resume path", req_id)
                ctx = self._build_context(body, req_id)
                session = self._load_session_checked(parts[2], ctx.tenant_id if ctx else "default", req_id)
                if session is None:
                    return
                approved, note = bool(body.get("approved", False)), str(body.get("note", ""))
                res = self._run_with_slot(req_id, lambda: parent.runner.resume(session, approved=approved, approver_note=note, context=ctx))
                if res is not None:
                    self._reply(HTTPStatus.OK, _result_to_dict(res), req_id or (res.context.trace_id if res.context else ""))

            def _handle_goal_start(self, body: dict[str, Any], req_id: str) -> None:
                objective = body.get("objective")
                if not isinstance(objective, str) or not objective.strip():
                    return self._err(HTTPStatus.BAD_REQUEST, "field 'objective' is required", req_id)
                ctx = self._build_context(body, req_id)
                tenant = ctx.tenant_id if ctx else "default"
                spec = GoalSpec.from_dict(body)
                if (existing := parent.goal_store.load(spec.goal_id)) is not None and existing.tenant_id != tenant:
                    return self._err(HTTPStatus.FORBIDDEN, "forbidden: goal belongs to another tenant", req_id)
                state = GoalState(goal_id=spec.goal_id, objective=spec.objective, session_id=spec.resolved_session_id(), tenant_id=tenant, user_id=ctx.user_id if ctx else "anonymous", status="running", spec=spec)
                parent.goal_store.save(state)
                dry_run = body.get("dry_run") if isinstance(body.get("dry_run"), bool) else None
                if not self._launch_goal_worker(spec.goal_id, ctx, dry_run=dry_run):
                    return self._err(HTTPStatus.CONFLICT, f"goal '{spec.goal_id}' is already running", req_id)
                self._reply(HTTPStatus.ACCEPTED, state.to_dict(), req_id or (ctx.trace_id if ctx else ""))

            def _handle_goal_cancel(self, path: str, body: dict[str, Any], req_id: str) -> None:
                parts = path.strip("/").split("/")
                if len(parts) != 4:
                    return self._err(HTTPStatus.NOT_FOUND, "invalid goal cancel path", req_id)
                goal_id = urllib_parse.unquote(parts[2])
                ctx = self._build_context(body, req_id)
                state = self._load_goal_checked(goal_id, ctx.tenant_id if ctx else "default", req_id)
                if state is None:
                    return
                self._cancel_goal_state(goal_id, state, str(body.get("reason") or "cancelled via HTTP API"))
                self._reply(HTTPStatus.OK, {"goal_id": goal_id, "cancelled": True}, req_id)

            def _handle_goal_resume(self, path: str, body: dict[str, Any], req_id: str) -> None:
                parts = path.strip("/").split("/")
                if len(parts) != 4:
                    return self._err(HTTPStatus.NOT_FOUND, "invalid goal resume path", req_id)
                goal_id = urllib_parse.unquote(parts[2])
                ctx = self._build_context(body, req_id)
                state = self._load_goal_checked(goal_id, ctx.tenant_id if ctx else "default", req_id)
                if state is None:
                    return
                approved = body.get("approved") if isinstance(body.get("approved"), bool) else None
                if state.status == "waiting_approval" and approved is None:
                    return self._err(HTTPStatus.BAD_REQUEST, f"goal '{goal_id}' is waiting_approval; 'approved' boolean is required", req_id)
                state.status = "running"
                parent.goal_store.save(state)
                if not self._launch_goal_worker(goal_id, ctx, approved=approved, approver_note=str(body.get("note", "")), extra_cycles=int(body.get("extra_cycles", 0))):
                    return self._err(HTTPStatus.CONFLICT, f"goal '{goal_id}' is already running", req_id)
                self._reply(HTTPStatus.ACCEPTED, state.to_dict(), req_id or (ctx.trace_id if ctx else ""))

            def _handle_a2a(self, body: dict[str, Any], req_id: str) -> None:
                meta_ctx = ((body.get("params") or {}).get("metadata") or {}).get("context")
                if isinstance(meta_ctx, dict):
                    data = dict(meta_ctx)
                    if req_id and not data.get("trace_id"):
                        data["trace_id"] = req_id
                    ctx = RunContext.from_dict(data)
                else:
                    tenant = (self.headers.get("X-Tenant-ID") or "").strip() or "default"
                    user = (self.headers.get("X-User-ID") or "").strip() or "anonymous"
                    ctx = RunContext(tenant_id=tenant, user_id=user, **({"trace_id": req_id} if req_id else {}))
                if str(body.get("method") or "") in {"message/stream", "SendStreamingMessage"}:
                    frames = (f"data: {json.dumps(f, ensure_ascii=False)}\n\n".encode("utf-8") for f in parent.a2a_adapter.stream_jsonrpc(body, context=ctx))
                    return self._stream_sse(frames, req_id, on_error=lambda exc: f"data: {json.dumps({'jsonrpc': '2.0', 'id': body.get('id'), 'error': {'code': -32603, 'message': str(exc)}})}\n\n".encode("utf-8"))
                self._reply(HTTPStatus.OK, parent.a2a_adapter.handle_jsonrpc(body, context=ctx), req_id)

            def _handle_a2ui_action(self, body: dict[str, Any], req_id: str) -> None:
                try:
                    action = A2UIUserAction.from_dict(body)
                except Exception as exc:
                    return self._err(HTTPStatus.BAD_REQUEST, str(exc), req_id)
                ctx = self._build_context(body, req_id, use_header_tenant=True)
                tenant = ctx.tenant_id if ctx else "default"

                if action.name in {"approve", "reject"}:
                    sid = str(action.context.get("session_id") or "")
                    if not sid:
                        return self._err(HTTPStatus.BAD_REQUEST, "action context requires 'session_id'", req_id)
                    session = self._load_session_checked(sid, tenant, req_id)
                    if session is None:
                        return
                    note = str(action.context.get("note") or f"a2ui:{action.name}")
                    res = self._run_with_slot(req_id, lambda: parent.runner.resume(session, approved=(action.name == "approve"), approver_note=note, context=ctx))
                    if res is not None:
                        if parent.runner.session_store is None:
                            parent._goal_session_store.save(session)
                        self._reply(HTTPStatus.OK, {"messages": render_result_surface(res, session_id=session.session_id), "result": _result_to_dict(res)}, req_id)
                    return

                if action.name in {"cancel_goal", "resume_goal"}:
                    gid = str(action.context.get("goal_id") or "")
                    state = self._load_goal_checked(gid, tenant, req_id)
                    if state is None:
                        return
                    if action.name == "cancel_goal":
                        self._cancel_goal_state(gid, state, "cancelled via A2UI userAction")
                        return self._reply(HTTPStatus.OK, {"messages": render_goal_surface(state), "goal": state.to_dict()}, req_id)
                    approved = action.context.get("approved") if isinstance(action.context.get("approved"), bool) else None
                    state.status = "running"
                    parent.goal_store.save(state)
                    if not self._launch_goal_worker(gid, ctx, approved=approved):
                        return self._err(HTTPStatus.CONFLICT, f"goal '{gid}' is already running", req_id)
                    return self._reply(HTTPStatus.ACCEPTED, {"messages": render_goal_surface(state), "goal": state.to_dict()}, req_id)

                self._err(HTTPStatus.BAD_REQUEST, f"unsupported A2UI action: {action.name}", req_id)

        return Handler

    def start_background(self) -> tuple[str, int]:
        if self._server is not None:
            addr = self._server.server_address
            return str(addr[0]), int(addr[1])
        self._server = _ReusableThreadingHTTPServer((self.host, self.port), self._make_handler())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        addr = self._server.server_address
        return str(addr[0]), int(addr[1])

    def serve_forever(self) -> None:
        if self._server is None:
            self._server = _ReusableThreadingHTTPServer((self.host, self.port), self._make_handler())
        self._server.serve_forever()

    def stop(self) -> None:
        with self._goals_lock:
            active = list(self._active_goals.values())
        for _thread, token in active:
            token.cancel("server shutting down")
        for thread, _token in active:
            thread.join(timeout=2.0)
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
