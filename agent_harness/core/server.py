"""Zero-dependency HTTP microservice wrapper (REST + SSE + Resume + Ops) built on stdlib ThreadingHTTPServer."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import threading
from typing import Any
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
        "deliveries": [
            {"sink": d.sink_name, "ok": d.ok, "skipped": d.skipped, "target": d.target, "detail": d.detail}
            for d in res.deliveries
        ],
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
            data[k] = [
                {"sink": r.sink_name, "ok": r.ok, "skipped": r.skipped, "target": r.target, "detail": r.detail}
                for r in v
            ]
        else:
            data[k] = v
    return {"type": ev.type, "step": ev.step, "data": data}


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class HarnessHTTPServer:
    """Production HTTP microservice exposing /healthz, /metrics, /v1/runs, /v1/runs/stream, /resume, /dlq/retry, and /quotas."""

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
            runner,
            session_store=self._goal_session_store,
            base_url=f"http://{host}:{port}",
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
        dlq_pending = 0
        if self.runner.output_sinks is not None and self.runner.output_sinks.dead_letter_store is not None:
            dlq_pending = len(self.runner.output_sinks.dead_letter_store.list_entries())
        with self._goals_lock:
            active_goals = len(self._active_goals)
        with self._metrics_lock:
            lines = [
                "# TYPE agent_harness_runs_total counter",
                f"agent_harness_runs_total {self._runs_total}",
                "# TYPE agent_harness_runs_by_reason counter",
            ]
            for reason, count in sorted(self._runs_by_reason.items()):
                safe_reason = reason.replace('"', '\\"')
                lines.append(f'agent_harness_runs_by_reason{{reason="{safe_reason}"}} {count}')
            lines.extend(
                [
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
            )
        return "\n".join(lines) + "\n"

    def _make_handler(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = parent.request_timeout_s

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _request_id(self) -> str:
                raw = (self.headers.get("X-Request-ID") or "").strip()
                return raw[:128] if raw else ""

            @staticmethod
            def _build_context(body: dict[str, Any], req_id: str) -> RunContext | None:
                ctx_raw = body.get("context")
                if isinstance(ctx_raw, dict):
                    data = dict(ctx_raw)
                    if req_id and not data.get("trace_id"):
                        data["trace_id"] = req_id
                    return RunContext.from_dict(data)
                return RunContext(trace_id=req_id) if req_id else None

            @staticmethod
            def _reply_headers(req_id: str | None, extra: dict[str, str] | None = None) -> dict[str, str] | None:
                headers = dict(extra) if extra else {}
                if req_id:
                    headers.setdefault("X-Request-ID", req_id)
                return headers or None

            def _acquire_slot(self, req_id: str) -> bool:
                if parent._concurrency_sem.acquire(blocking=False):
                    return True
                parent._record_concurrency_rejection()
                self._send_json(
                    HTTPStatus.TOO_MANY_REQUESTS,
                    {"error": "too many concurrent runs; retry shortly"},
                    extra_headers=self._reply_headers(req_id, {"Retry-After": "1"}),
                )
                return False

            def _send_bytes(
                self, status: int, content_type: str, body: bytes, extra_headers: dict[str, str] | None = None
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                if extra_headers:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(body)

            def _send_json(
                self, status: int, payload: dict[str, Any], extra_headers: dict[str, str] | None = None
            ) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self._send_bytes(status, "application/json; charset=utf-8", body, extra_headers=extra_headers)

            def _read_json(self) -> dict[str, Any]:
                raw_len = self.headers.get("Content-Length") or "0"
                try:
                    length = int(raw_len)
                except ValueError as exc:
                    raise ValueError("invalid Content-Length header") from exc
                if length < 0:
                    raise ValueError("negative Content-Length header")
                if length > parent.max_body_bytes:
                    raise _PayloadTooLargeError(f"payload exceeds max_body_bytes ({parent.max_body_bytes})")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                data = json.loads(raw.decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("JSON body must be an object.")
                return data

            def _authorized(self) -> bool:
                if not parent.api_key:
                    return True
                auth = self.headers.get("Authorization") or ""
                x_key = self.headers.get("X-API-Key") or ""
                bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
                candidate = bearer or x_key.strip()
                return bool(candidate) and hmac.compare_digest(candidate, parent.api_key)

            def _tenant_for_get(self) -> str:
                header_tenant = (self.headers.get("X-Tenant-ID") or "").strip()
                if header_tenant:
                    return header_tenant
                qs = urllib_parse.urlsplit(self.path).query
                params = urllib_parse.parse_qs(qs)
                if "tenant_id" in params and params["tenant_id"]:
                    return params["tenant_id"][0]
                return "default"

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                req_id = self._request_id()
                if path in {"/.well-known/agent-card.json", "/.well-known/agent.json"}:
                    host_hdr = (self.headers.get("Host") or "").strip()
                    base_url = f"http://{host_hdr}" if host_hdr else None
                    card = parent.a2a_adapter.agent_card(base_url=base_url)
                    self._send_json(HTTPStatus.OK, card.to_dict(), extra_headers=self._reply_headers(req_id))
                    return

                if path == "/healthz":
                    from .. import __version__

                    self._send_json(
                        HTTPStatus.OK,
                        {"status": "ok", "version": __version__, "branch": parent.runner.branch_name},
                    )
                    return

                if path == "/metrics":
                    text = parent.render_prometheus_metrics()
                    self._send_bytes(HTTPStatus.OK, "text/plain; version=0.0.4; charset=utf-8", text.encode("utf-8"))
                    return

                if path.startswith("/v1/"):
                    if not self._authorized():
                        self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"}, extra_headers=self._reply_headers(req_id))
                        return
                    if path == "/v1/goals":
                        states = parent.goal_store.list_states(tenant_id=self._tenant_for_get())
                        self._send_json(
                            HTTPStatus.OK,
                            {"goals": [s.to_dict() for s in states]},
                            extra_headers=self._reply_headers(req_id),
                        )
                        return
                    if path.startswith("/v1/goals/"):
                        goal_id = urllib_parse.unquote(path[len("/v1/goals/") :]).strip("/")
                        if not goal_id or "/" in goal_id:
                            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "valid goal_id is required"}, extra_headers=self._reply_headers(req_id))
                            return
                        state = parent.goal_store.load(goal_id)
                        if state is None:
                            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"goal '{goal_id}' not found"}, extra_headers=self._reply_headers(req_id))
                            return
                        if state.tenant_id != self._tenant_for_get():
                            self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden: goal belongs to another tenant"}, extra_headers=self._reply_headers(req_id))
                            return
                        qs_params = urllib_parse.parse_qs(urllib_parse.urlsplit(self.path).query)
                        if (qs_params.get("format") or [""])[0].lower() == "a2ui":
                            self._send_json(
                                HTTPStatus.OK,
                                {"goal": state.to_dict(), "messages": render_goal_surface(state)},
                                extra_headers=self._reply_headers(req_id),
                            )
                            return
                        self._send_json(HTTPStatus.OK, state.to_dict(), extra_headers=self._reply_headers(req_id))
                        return
                    if path.startswith("/v1/quotas/"):
                        tenant_id = urllib_parse.unquote(path[len("/v1/quotas/") :]).strip("/")
                        if not tenant_id:
                            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "tenant_id is required"})
                            return
                        if parent.runner.quota_manager is None:
                            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "runner has no quota_manager configured"})
                            return
                        self._send_json(HTTPStatus.OK, parent.runner.quota_manager.snapshot(tenant_id))
                        return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                req_id = self._request_id()
                if (path.startswith("/v1/") or path in {"/a2a", "/a2a/v1"}) and not self._authorized():
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"}, extra_headers=self._reply_headers(req_id))
                    return

                try:
                    body = self._read_json()
                except _PayloadTooLargeError as exc:
                    self._send_json(
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        {"error": str(exc)},
                        extra_headers=self._reply_headers(req_id),
                    )
                    return
                except Exception as exc:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": f"invalid JSON: {exc}"},
                        extra_headers=self._reply_headers(req_id),
                    )
                    return

                if path in {"/a2a", "/a2a/v1"}:
                    self._handle_a2a(body, req_id)
                elif path == "/v1/a2ui/action":
                    self._handle_a2ui_action(body, req_id)
                elif path == "/v1/dlq/retry":
                    self._handle_dlq_retry(req_id)
                elif path in {"/v1/runs", "/v1/runs/stream"}:
                    self._handle_runs(path, body, req_id)
                elif path == "/v1/goals":
                    self._handle_goal_start(body, req_id)
                elif path.startswith("/v1/goals/") and path.endswith("/cancel"):
                    self._handle_goal_cancel(path, body, req_id)
                elif path.startswith("/v1/goals/") and path.endswith("/resume"):
                    self._handle_goal_resume(path, body, req_id)
                elif path.startswith("/v1/sessions/") and path.endswith("/resume"):
                    self._handle_resume(path, body, req_id)
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"}, extra_headers=self._reply_headers(req_id))

            def _handle_dlq_retry(self, req_id: str) -> None:
                pipeline = parent.runner.output_sinks
                if pipeline is None or pipeline.dead_letter_store is None:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "runner has no dead_letter_store configured"},
                        extra_headers=self._reply_headers(req_id),
                    )
                    return
                try:
                    receipts = pipeline.retry_dead_letters()
                except Exception as exc:
                    parent._record_error_metric()
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {"error": f"{type(exc).__name__}: {exc}"},
                        extra_headers=self._reply_headers(req_id),
                    )
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "replayed": len(receipts),
                        "receipts": [
                            {"sink": r.sink_name, "ok": r.ok, "skipped": r.skipped, "target": r.target, "detail": r.detail}
                            for r in receipts
                        ],
                    },
                    extra_headers=self._reply_headers(req_id),
                )

            def _handle_runs(self, path: str, body: dict[str, Any], req_id: str) -> None:
                prompt = body.get("prompt")
                if not isinstance(prompt, str) or not prompt:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "field 'prompt' is required"},
                        extra_headers=self._reply_headers(req_id),
                    )
                    return
                ctx = self._build_context(body, req_id)
                effective_tenant = ctx.tenant_id if ctx else "default"
                atts = [Attachment.from_dict(a) for a in (body.get("attachments") or []) if isinstance(a, dict)]
                schema = body.get("response_schema") if isinstance(body.get("response_schema"), dict) else None
                dry_run = body.get("dry_run") if isinstance(body.get("dry_run"), bool) else None

                session: Session | None = None
                session_id = body.get("session_id")
                if isinstance(session_id, str) and session_id:
                    store = parent.runner.session_store
                    loaded = store.load(session_id) if store else None
                    if loaded is not None and loaded.tenant_id != effective_tenant:
                        self._send_json(
                            HTTPStatus.FORBIDDEN,
                            {"error": "forbidden: session belongs to another tenant"},
                            extra_headers=self._reply_headers(req_id),
                        )
                        return
                    session = loaded or Session(
                        session_id=session_id,
                        branch=parent.runner.branch_name,
                        tenant_id=effective_tenant,
                    )

                if not self._acquire_slot(req_id):
                    return

                if path == "/v1/runs":
                    try:
                        res = parent.runner.run(
                            prompt,
                            attachments=atts or None,
                            session=session,
                            context=ctx,
                            response_schema=schema,
                            dry_run=dry_run,
                        )
                    except Exception as exc:
                        parent._record_error_metric()
                        self._send_json(
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                            {"error": f"{type(exc).__name__}: {exc}"},
                            extra_headers=self._reply_headers(req_id),
                        )
                        return
                    finally:
                        parent._concurrency_sem.release()
                    parent._record_result_metrics(res)
                    resp_req_id = req_id or (res.context.trace_id if res.context else "")
                    self._send_json(HTTPStatus.OK, _result_to_dict(res), extra_headers=self._reply_headers(resp_req_id))
                    return

                self._handle_run_stream(prompt, atts, session, ctx, schema, dry_run, req_id)

            def _handle_run_stream(
                self,
                prompt: str,
                atts: list[Attachment],
                session: Session | None,
                ctx: RunContext | None,
                schema: dict[str, Any] | None,
                dry_run: bool | None,
                req_id: str,
            ) -> None:
                sse_req_id = req_id or (ctx.trace_id if ctx else "")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                if sse_req_id:
                    self.send_header("X-Request-ID", sse_req_id)
                self.end_headers()
                cancel_token = CancelToken()
                try:
                    for ev in parent.runner.run_stream(
                        prompt,
                        attachments=atts or None,
                        session=session,
                        context=ctx,
                        cancel_token=cancel_token,
                        response_schema=schema,
                        dry_run=dry_run,
                        stream_tokens=True,
                    ):
                        if ev.type == "run_end" and isinstance(ev.data.get("result"), RunResult):
                            parent._record_result_metrics(ev.data["result"])
                        payload = json.dumps(_event_to_dict(ev), ensure_ascii=False)
                        frame = f"event: {ev.type}\ndata: {payload}\n\n".encode("utf-8")
                        try:
                            self.wfile.write(frame)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            cancel_token.cancel("client disconnected")
                            break
                except Exception as exc:
                    parent._record_error_metric()
                    err_frame = f"event: error\ndata: {json.dumps({'error': f'{type(exc).__name__}: {exc}'})}\n\n".encode("utf-8")
                    try:
                        self.wfile.write(err_frame)
                        self.wfile.flush()
                    except OSError:
                        pass
                finally:
                    parent._concurrency_sem.release()
                self.close_connection = True

            def _handle_resume(self, path: str, body: dict[str, Any], req_id: str) -> None:
                parts = path.strip("/").split("/")
                if len(parts) != 4:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "invalid resume path"}, extra_headers=self._reply_headers(req_id))
                    return
                session_id = parts[2]
                store = parent.runner.session_store
                if store is None:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "runner has no session_store configured"},
                        extra_headers=self._reply_headers(req_id),
                    )
                    return
                session = store.load(session_id)
                if session is None:
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"error": f"session '{session_id}' not found"},
                        extra_headers=self._reply_headers(req_id),
                    )
                    return
                ctx = self._build_context(body, req_id)
                effective_tenant = ctx.tenant_id if ctx else "default"
                if session.tenant_id != effective_tenant:
                    self._send_json(
                        HTTPStatus.FORBIDDEN,
                        {"error": "forbidden: session belongs to another tenant"},
                        extra_headers=self._reply_headers(req_id),
                    )
                    return
                if session.pending_approval is None:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": f"session '{session_id}' has no pending approval"},
                        extra_headers=self._reply_headers(req_id),
                    )
                    return
                approved = bool(body.get("approved", False))
                note = str(body.get("note", ""))
                if not self._acquire_slot(req_id):
                    return
                try:
                    res = parent.runner.resume(session, approved=approved, approver_note=note, context=ctx)
                except Exception as exc:
                    parent._record_error_metric()
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {"error": f"{type(exc).__name__}: {exc}"},
                        extra_headers=self._reply_headers(req_id),
                    )
                    return
                finally:
                    parent._concurrency_sem.release()
                parent._record_result_metrics(res)
                resp_req_id = req_id or (res.context.trace_id if res.context else "")
                self._send_json(HTTPStatus.OK, _result_to_dict(res), extra_headers=self._reply_headers(resp_req_id))

            def _launch_goal_worker(
                self,
                goal_id: str,
                ctx: RunContext | None,
                *,
                approved: bool | None = None,
                note: str = "",
                extra_cycles: int = 0,
                dry_run: bool | None = None,
            ) -> bool:
                token = CancelToken()
                goal_runner = GoalRunner(
                    parent.runner,
                    goal_store=parent.goal_store,
                    session_store=parent._goal_session_store,
                    progress_sinks=parent.runner.output_sinks,
                )

                def _run() -> None:
                    try:
                        goal_runner.resume(
                            goal_id,
                            approved=approved,
                            approver_note=note,
                            extra_cycles=extra_cycles,
                            context=ctx,
                            cancel_token=token,
                            dry_run=dry_run,
                        )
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

            def _handle_goal_start(self, body: dict[str, Any], req_id: str) -> None:
                objective = body.get("objective")
                if not isinstance(objective, str) or not objective.strip():
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "field 'objective' is required"}, extra_headers=self._reply_headers(req_id))
                    return
                ctx = self._build_context(body, req_id)
                effective_tenant = ctx.tenant_id if ctx else "default"
                spec = GoalSpec.from_dict(body)
                existing = parent.goal_store.load(spec.goal_id)
                if existing is not None and existing.tenant_id != effective_tenant:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden: goal belongs to another tenant"}, extra_headers=self._reply_headers(req_id))
                    return
                state = GoalState(
                    goal_id=spec.goal_id,
                    objective=spec.objective,
                    session_id=spec.resolved_session_id(),
                    tenant_id=effective_tenant,
                    user_id=ctx.user_id if ctx else "anonymous",
                    status="running",
                    spec=spec,
                )
                parent.goal_store.save(state)
                dry_run = body.get("dry_run") if isinstance(body.get("dry_run"), bool) else None
                if not self._launch_goal_worker(spec.goal_id, ctx, dry_run=dry_run):
                    self._send_json(HTTPStatus.CONFLICT, {"error": f"goal '{spec.goal_id}' is already running"}, extra_headers=self._reply_headers(req_id))
                    return
                resp_req_id = req_id or (ctx.trace_id if ctx else "")
                self._send_json(HTTPStatus.ACCEPTED, state.to_dict(), extra_headers=self._reply_headers(resp_req_id))

            def _extract_a2a_context(self, body: dict[str, Any], req_id: str) -> RunContext:
                meta_ctx = ((body.get("params") or {}).get("metadata") or {}).get("context")
                if isinstance(meta_ctx, dict):
                    data = dict(meta_ctx)
                    if req_id and not data.get("trace_id"):
                        data["trace_id"] = req_id
                    return RunContext.from_dict(data)
                tenant = (self.headers.get("X-Tenant-ID") or "").strip() or "default"
                user = (self.headers.get("X-User-ID") or "").strip() or "anonymous"
                return RunContext(tenant_id=tenant, user_id=user, trace_id=req_id) if req_id else RunContext(tenant_id=tenant, user_id=user)

            def _handle_a2a(self, body: dict[str, Any], req_id: str) -> None:
                ctx = self._extract_a2a_context(body, req_id)
                method = str(body.get("method") or "")
                if method in {"message/stream", "SendStreamingMessage"}:
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    if req_id:
                        self.send_header("X-Request-ID", req_id)
                    self.end_headers()
                    try:
                        for frame_obj in parent.a2a_adapter.stream_jsonrpc(body, context=ctx):
                            frame = f"data: {json.dumps(frame_obj, ensure_ascii=False)}\n\n".encode("utf-8")
                            try:
                                self.wfile.write(frame)
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                break
                    except Exception as exc:
                        parent._record_error_metric()
                        err_obj = {"jsonrpc": "2.0", "id": body.get("id"), "error": {"code": -32603, "message": str(exc)}}
                        try:
                            self.wfile.write(f"data: {json.dumps(err_obj)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        except OSError:
                            pass
                    self.close_connection = True
                    return

                rpc_resp = parent.a2a_adapter.handle_jsonrpc(body, context=ctx)
                self._send_json(HTTPStatus.OK, rpc_resp, extra_headers=self._reply_headers(req_id))

            def _handle_a2ui_action(self, body: dict[str, Any], req_id: str) -> None:
                try:
                    action = A2UIUserAction.from_dict(body)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)}, extra_headers=self._reply_headers(req_id))
                    return
                ctx = self._build_context(body, req_id)
                if ctx is None:
                    header_tenant = (self.headers.get("X-Tenant-ID") or "").strip()
                    if header_tenant:
                        ctx = RunContext(tenant_id=header_tenant, trace_id=req_id) if req_id else RunContext(tenant_id=header_tenant)
                effective_tenant = ctx.tenant_id if ctx else "default"

                if action.name in {"approve", "reject"}:
                    session_id = str(action.context.get("session_id") or "")
                    if not session_id:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "action context requires 'session_id'"}, extra_headers=self._reply_headers(req_id))
                        return
                    store = parent.runner.session_store or parent._goal_session_store
                    session = store.load(session_id)
                    if session is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"session '{session_id}' not found"}, extra_headers=self._reply_headers(req_id))
                        return
                    if session.tenant_id != effective_tenant:
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden: session belongs to another tenant"}, extra_headers=self._reply_headers(req_id))
                        return
                    if session.pending_approval is None:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"session '{session_id}' has no pending approval"}, extra_headers=self._reply_headers(req_id))
                        return
                    if not self._acquire_slot(req_id):
                        return
                    try:
                        res = parent.runner.resume(
                            session,
                            approved=(action.name == "approve"),
                            approver_note=str(action.context.get("note") or f"a2ui:{action.name}"),
                            context=ctx,
                        )
                        if parent.runner.session_store is None:
                            store.save(session)
                    except Exception as exc:
                        parent._record_error_metric()
                        self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"}, extra_headers=self._reply_headers(req_id))
                        return
                    finally:
                        parent._concurrency_sem.release()
                    parent._record_result_metrics(res)
                    self._send_json(
                        HTTPStatus.OK,
                        {"messages": render_result_surface(res, session_id=session.session_id), "result": _result_to_dict(res)},
                        extra_headers=self._reply_headers(req_id),
                    )
                    return

                if action.name == "cancel_goal":
                    goal_id = str(action.context.get("goal_id") or "")
                    state = parent.goal_store.load(goal_id) if goal_id else None
                    if state is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"goal '{goal_id}' not found"}, extra_headers=self._reply_headers(req_id))
                        return
                    if state.tenant_id != effective_tenant:
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden: goal belongs to another tenant"}, extra_headers=self._reply_headers(req_id))
                        return
                    with parent._goals_lock:
                        active = parent._active_goals.get(goal_id)
                    if active is not None:
                        active[1].cancel("cancelled via A2UI userAction")
                    elif state.status == "running":
                        state.status = "cancelled"
                        parent.goal_store.save(state)
                    self._send_json(
                        HTTPStatus.OK,
                        {"messages": render_goal_surface(state), "goal": state.to_dict()},
                        extra_headers=self._reply_headers(req_id),
                    )
                    return

                if action.name == "resume_goal":
                    goal_id = str(action.context.get("goal_id") or "")
                    state = parent.goal_store.load(goal_id) if goal_id else None
                    if state is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"goal '{goal_id}' not found"}, extra_headers=self._reply_headers(req_id))
                        return
                    if state.tenant_id != effective_tenant:
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden: goal belongs to another tenant"}, extra_headers=self._reply_headers(req_id))
                        return
                    approved = action.context.get("approved") if isinstance(action.context.get("approved"), bool) else None
                    state.status = "running"
                    parent.goal_store.save(state)
                    if not self._launch_goal_worker(goal_id, ctx, approved=approved):
                        self._send_json(HTTPStatus.CONFLICT, {"error": f"goal '{goal_id}' is already running"}, extra_headers=self._reply_headers(req_id))
                        return
                    self._send_json(
                        HTTPStatus.ACCEPTED,
                        {"messages": render_goal_surface(state), "goal": state.to_dict()},
                        extra_headers=self._reply_headers(req_id),
                    )
                    return

                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"unsupported A2UI action: {action.name}"}, extra_headers=self._reply_headers(req_id))

            def _handle_goal_cancel(self, path: str, body: dict[str, Any], req_id: str) -> None:
                parts = path.strip("/").split("/")
                if len(parts) != 4:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "invalid goal cancel path"}, extra_headers=self._reply_headers(req_id))
                    return
                goal_id = urllib_parse.unquote(parts[2])
                state = parent.goal_store.load(goal_id)
                if state is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"goal '{goal_id}' not found"}, extra_headers=self._reply_headers(req_id))
                    return
                ctx = self._build_context(body, req_id)
                effective_tenant = ctx.tenant_id if ctx else "default"
                if state.tenant_id != effective_tenant:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden: goal belongs to another tenant"}, extra_headers=self._reply_headers(req_id))
                    return
                with parent._goals_lock:
                    active = parent._active_goals.get(goal_id)
                if active is not None:
                    active[1].cancel(str(body.get("reason") or "cancelled via HTTP API"))
                elif state.status == "running":
                    state.status = "cancelled"
                    parent.goal_store.save(state)
                self._send_json(HTTPStatus.OK, {"goal_id": goal_id, "cancelled": True}, extra_headers=self._reply_headers(req_id))

            def _handle_goal_resume(self, path: str, body: dict[str, Any], req_id: str) -> None:
                parts = path.strip("/").split("/")
                if len(parts) != 4:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "invalid goal resume path"}, extra_headers=self._reply_headers(req_id))
                    return
                goal_id = urllib_parse.unquote(parts[2])
                state = parent.goal_store.load(goal_id)
                if state is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"goal '{goal_id}' not found"}, extra_headers=self._reply_headers(req_id))
                    return
                ctx = self._build_context(body, req_id)
                effective_tenant = ctx.tenant_id if ctx else "default"
                if state.tenant_id != effective_tenant:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden: goal belongs to another tenant"}, extra_headers=self._reply_headers(req_id))
                    return
                approved = body.get("approved") if isinstance(body.get("approved"), bool) else None
                if state.status == "waiting_approval" and approved is None:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": f"goal '{goal_id}' is waiting_approval; 'approved' boolean is required"},
                        extra_headers=self._reply_headers(req_id),
                    )
                    return
                note = str(body.get("note", ""))
                extra_cycles = int(body.get("extra_cycles", 0))
                state.status = "running"
                parent.goal_store.save(state)
                if not self._launch_goal_worker(goal_id, ctx, approved=approved, note=note, extra_cycles=extra_cycles):
                    self._send_json(HTTPStatus.CONFLICT, {"error": f"goal '{goal_id}' is already running"}, extra_headers=self._reply_headers(req_id))
                    return
                resp_req_id = req_id or (ctx.trace_id if ctx else "")
                self._send_json(HTTPStatus.ACCEPTED, state.to_dict(), extra_headers=self._reply_headers(resp_req_id))

            def _extract_a2a_context(self, body: dict[str, Any], req_id: str) -> RunContext:
                meta_ctx = ((body.get("params") or {}).get("metadata") or {}).get("context")
                if isinstance(meta_ctx, dict):
                    data = dict(meta_ctx)
                    if req_id and not data.get("trace_id"):
                        data["trace_id"] = req_id
                    return RunContext.from_dict(data)
                tenant = (self.headers.get("X-Tenant-ID") or "").strip() or "default"
                user = (self.headers.get("X-User-ID") or "").strip() or "anonymous"
                return RunContext(tenant_id=tenant, user_id=user, trace_id=req_id) if req_id else RunContext(tenant_id=tenant, user_id=user)

            def _handle_a2a(self, body: dict[str, Any], req_id: str) -> None:
                ctx = self._extract_a2a_context(body, req_id)
                method = str(body.get("method") or "")
                if method in {"message/stream", "SendStreamingMessage"}:
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    if req_id:
                        self.send_header("X-Request-ID", req_id)
                    self.end_headers()
                    try:
                        for frame_obj in parent.a2a_adapter.stream_jsonrpc(body, context=ctx):
                            frame = f"data: {json.dumps(frame_obj, ensure_ascii=False)}\n\n".encode("utf-8")
                            try:
                                self.wfile.write(frame)
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                break
                    except Exception as exc:
                        parent._record_error_metric()
                        err_obj = {"jsonrpc": "2.0", "id": body.get("id"), "error": {"code": -32603, "message": str(exc)}}
                        try:
                            self.wfile.write(f"data: {json.dumps(err_obj)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        except OSError:
                            pass
                    self.close_connection = True
                    return

                rpc_resp = parent.a2a_adapter.handle_jsonrpc(body, context=ctx)
                self._send_json(HTTPStatus.OK, rpc_resp, extra_headers=self._reply_headers(req_id))

            def _handle_a2ui_action(self, body: dict[str, Any], req_id: str) -> None:
                try:
                    action = A2UIUserAction.from_dict(body)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)}, extra_headers=self._reply_headers(req_id))
                    return
                ctx = self._build_context(body, req_id)
                if ctx is None:
                    header_tenant = (self.headers.get("X-Tenant-ID") or "").strip()
                    if header_tenant:
                        ctx = RunContext(tenant_id=header_tenant, trace_id=req_id) if req_id else RunContext(tenant_id=header_tenant)
                effective_tenant = ctx.tenant_id if ctx else "default"

                if action.name in {"approve", "reject"}:
                    session_id = str(action.context.get("session_id") or "")
                    if not session_id:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "action context requires 'session_id'"}, extra_headers=self._reply_headers(req_id))
                        return
                    store = parent.runner.session_store or parent._goal_session_store
                    session = store.load(session_id)
                    if session is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"session '{session_id}' not found"}, extra_headers=self._reply_headers(req_id))
                        return
                    if session.tenant_id != effective_tenant:
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden: session belongs to another tenant"}, extra_headers=self._reply_headers(req_id))
                        return
                    if session.pending_approval is None:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"session '{session_id}' has no pending approval"}, extra_headers=self._reply_headers(req_id))
                        return
                    if not self._acquire_slot(req_id):
                        return
                    try:
                        res = parent.runner.resume(
                            session,
                            approved=(action.name == "approve"),
                            approver_note=str(action.context.get("note") or f"a2ui:{action.name}"),
                            context=ctx,
                        )
                        if parent.runner.session_store is None:
                            store.save(session)
                    except Exception as exc:
                        parent._record_error_metric()
                        self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"}, extra_headers=self._reply_headers(req_id))
                        return
                    finally:
                        parent._concurrency_sem.release()
                    parent._record_result_metrics(res)
                    self._send_json(
                        HTTPStatus.OK,
                        {"messages": render_result_surface(res, session_id=session.session_id), "result": _result_to_dict(res)},
                        extra_headers=self._reply_headers(req_id),
                    )
                    return

                if action.name == "cancel_goal":
                    goal_id = str(action.context.get("goal_id") or "")
                    state = parent.goal_store.load(goal_id) if goal_id else None
                    if state is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"goal '{goal_id}' not found"}, extra_headers=self._reply_headers(req_id))
                        return
                    if state.tenant_id != effective_tenant:
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden: goal belongs to another tenant"}, extra_headers=self._reply_headers(req_id))
                        return
                    with parent._goals_lock:
                        active = parent._active_goals.get(goal_id)
                    if active is not None:
                        active[1].cancel("cancelled via A2UI userAction")
                    elif state.status == "running":
                        state.status = "cancelled"
                        parent.goal_store.save(state)
                    self._send_json(
                        HTTPStatus.OK,
                        {"messages": render_goal_surface(state), "goal": state.to_dict()},
                        extra_headers=self._reply_headers(req_id),
                    )
                    return

                if action.name == "resume_goal":
                    goal_id = str(action.context.get("goal_id") or "")
                    state = parent.goal_store.load(goal_id) if goal_id else None
                    if state is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"goal '{goal_id}' not found"}, extra_headers=self._reply_headers(req_id))
                        return
                    if state.tenant_id != effective_tenant:
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden: goal belongs to another tenant"}, extra_headers=self._reply_headers(req_id))
                        return
                    approved = action.context.get("approved") if isinstance(action.context.get("approved"), bool) else None
                    state.status = "running"
                    parent.goal_store.save(state)
                    if not self._launch_goal_worker(goal_id, ctx, approved=approved):
                        self._send_json(HTTPStatus.CONFLICT, {"error": f"goal '{goal_id}' is already running"}, extra_headers=self._reply_headers(req_id))
                        return
                    self._send_json(
                        HTTPStatus.ACCEPTED,
                        {"messages": render_goal_surface(state), "goal": state.to_dict()},
                        extra_headers=self._reply_headers(req_id),
                    )
                    return

                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"unsupported A2UI action: {action.name}"}, extra_headers=self._reply_headers(req_id))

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
