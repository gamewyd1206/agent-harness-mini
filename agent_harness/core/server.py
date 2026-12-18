"""Zero-dependency HTTP microservice wrapper (REST + SSE + Resume) built on stdlib ThreadingHTTPServer."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import threading
from typing import Any

from .runner import AgentRunner
from .session import Session
from .types import Attachment, Event, RunContext, RunResult


def _result_to_dict(res: RunResult) -> dict[str, Any]:
    return {
        "run_id": res.run_id,
        "branch": res.branch,
        "provider": res.provider,
        "final_output": res.final_output,
        "parsed_output": res.parsed_output,
        "steps": res.steps,
        "stopped_reason": res.stopped_reason,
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
    """Embeds an AgentRunner behind HTTP endpoints (/healthz, /v1/runs, /v1/runs/stream, /v1/sessions/:id/resume)."""

    def __init__(
        self,
        runner: AgentRunner,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        api_key: str | None = None,
    ) -> None:
        self.runner = runner
        self.host = host
        self.port = port
        self.api_key = api_key
        self._server: _ReusableThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _make_handler(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length") or "0")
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
                if self.path.split("?", 1)[0] == "/healthz":
                    self._send_json(
                        HTTPStatus.OK,
                        {"status": "ok", "version": "0.6.0", "branch": parent.runner.branch_name},
                    )
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path.startswith("/v1/") and not self._authorized():
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                    return

                try:
                    body = self._read_json()
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"invalid JSON: {exc}"})
                    return

                if path in {"/v1/runs", "/v1/runs/stream"}:
                    prompt = body.get("prompt")
                    if not isinstance(prompt, str) or not prompt:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "field 'prompt' is required"})
                        return
                    ctx_raw = body.get("context")
                    ctx = RunContext.from_dict(ctx_raw) if isinstance(ctx_raw, dict) else None
                    atts = [Attachment.from_dict(a) for a in (body.get("attachments") or []) if isinstance(a, dict)]
                    schema = body.get("response_schema") if isinstance(body.get("response_schema"), dict) else None
                    dry_run = body.get("dry_run") if isinstance(body.get("dry_run"), bool) else None

                    session: Session | None = None
                    session_id = body.get("session_id")
                    if isinstance(session_id, str) and session_id:
                        store = parent.runner.session_store
                        loaded = store.load(session_id) if store else None
                        session = loaded or Session(
                            session_id=session_id,
                            branch=parent.runner.branch_name,
                            tenant_id=ctx.tenant_id if ctx else "default",
                        )

                    if path == "/v1/runs":
                        res = parent.runner.run(
                            prompt,
                            attachments=atts or None,
                            session=session,
                            context=ctx,
                            response_schema=schema,
                            dry_run=dry_run,
                        )
                        self._send_json(HTTPStatus.OK, _result_to_dict(res))
                        return

                    # /v1/runs/stream (SSE)
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for ev in parent.runner.run_stream(
                        prompt,
                        attachments=atts or None,
                        session=session,
                        context=ctx,
                        response_schema=schema,
                        dry_run=dry_run,
                        stream_tokens=True,
                    ):
                        payload = json.dumps(_event_to_dict(ev), ensure_ascii=False)
                        frame = f"event: {ev.type}\ndata: {payload}\n\n".encode("utf-8")
                        self.wfile.write(frame)
                        self.wfile.flush()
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
                    if session.pending_approval is None:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"session '{session_id}' has no pending approval"})
                        return
                    approved = bool(body.get("approved", False))
                    note = str(body.get("note", ""))
                    ctx_raw = body.get("context")
                    ctx = RunContext.from_dict(ctx_raw) if isinstance(ctx_raw, dict) else None
                    res = parent.runner.resume(session, approved=approved, approver_note=note, context=ctx)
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
