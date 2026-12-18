"""Zero-dependency HTTP microservice wrapper (REST + SSE + Resume + Ops) built on stdlib ThreadingHTTPServer."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import threading
from typing import Any
from urllib import parse as urllib_parse

from .runner import AgentRunner
from .session import Session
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
    ) -> None:
        self.runner = runner
        self.host = host
        self.port = port
        self.api_key = api_key
        self.max_body_bytes = max(1, int(max_body_bytes))
        self.max_concurrent_runs = max(1, int(max_concurrent_runs))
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
                ]
            )
        return "\n".join(lines) + "\n"

    def _make_handler(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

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

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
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
                        self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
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
                if path.startswith("/v1/") and not self._authorized():
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                    return

                try:
                    body = self._read_json()
                except _PayloadTooLargeError as exc:
                    self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": str(exc)})
                    return
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"invalid JSON: {exc}"})
                    return

                if path == "/v1/dlq/retry":
                    pipeline = parent.runner.output_sinks
                    if pipeline is None or pipeline.dead_letter_store is None:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "runner has no dead_letter_store configured"})
                        return
                    try:
                        receipts = pipeline.retry_dead_letters()
                    except Exception as exc:
                        parent._record_error_metric()
                        self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"})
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
                    )
                    return

                if path in {"/v1/runs", "/v1/runs/stream"}:
                    prompt = body.get("prompt")
                    if not isinstance(prompt, str) or not prompt:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "field 'prompt' is required"})
                        return
                    ctx_raw = body.get("context")
                    ctx = RunContext.from_dict(ctx_raw) if isinstance(ctx_raw, dict) else None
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
                            self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden: session belongs to another tenant"})
                            return
                        session = loaded or Session(
                            session_id=session_id,
                            branch=parent.runner.branch_name,
                            tenant_id=effective_tenant,
                        )

                    if not parent._concurrency_sem.acquire(blocking=False):
                        parent._record_concurrency_rejection()
                        self._send_json(
                            HTTPStatus.TOO_MANY_REQUESTS,
                            {"error": "too many concurrent runs; retry shortly"},
                            extra_headers={"Retry-After": "1"},
                        )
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
                            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"})
                            return
                        finally:
                            parent._concurrency_sem.release()
                        parent._record_result_metrics(res)
                        self._send_json(HTTPStatus.OK, _result_to_dict(res))
                        return

                    # /v1/runs/stream (SSE)
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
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
                    return

                if path.startswith("/v1/sessions/") and path.endswith("/resume"):
                    parts = path.strip("/").split("/")
                    if len(parts) != 4:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "invalid resume path"})
                        return
                    session_id = parts[2]
                    store = parent.runner.session_store
                    if store is None:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "runner has no session_store configured"})
                        return
                    session = store.load(session_id)
                    if session is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"session '{session_id}' not found"})
                        return
                    ctx_raw = body.get("context")
                    ctx = RunContext.from_dict(ctx_raw) if isinstance(ctx_raw, dict) else None
                    effective_tenant = ctx.tenant_id if ctx else "default"
                    if session.tenant_id != effective_tenant:
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden: session belongs to another tenant"})
                        return
                    if session.pending_approval is None:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"session '{session_id}' has no pending approval"})
                        return
                    approved = bool(body.get("approved", False))
                    note = str(body.get("note", ""))
                    if not parent._concurrency_sem.acquire(blocking=False):
                        parent._record_concurrency_rejection()
                        self._send_json(
                            HTTPStatus.TOO_MANY_REQUESTS,
                            {"error": "too many concurrent runs; retry shortly"},
                            extra_headers={"Retry-After": "1"},
                        )
                        return
                    try:
                        res = parent.runner.resume(session, approved=approved, approver_note=note, context=ctx)
                    except Exception as exc:
                        parent._record_error_metric()
                        self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"})
                        return
                    finally:
                        parent._concurrency_sem.release()
                    parent._record_result_metrics(res)
                    self._send_json(HTTPStatus.OK, _result_to_dict(res))
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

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
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
