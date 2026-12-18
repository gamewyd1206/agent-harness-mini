"""HTTP microservice security, tenant isolation, payload limits, SSE disconnect, and ops endpoint tests."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from urllib import error as urllib_error, request as urllib_request

from agent_harness import (
    AgentRunner,
    CallbackOutputSink,
    DeliveryPipeline,
    FileDeadLetterStore,
    HarnessHTTPServer,
    MemorySessionStore,
    MockProvider,
    ModelResponse,
    PolicyHook,
    QuotaManager,
    QuotaRule,
    ToolCall,
    ToolRegistry,
    __version__,
    tool,
)


class TestHarnessHTTPServer(unittest.TestCase):
    def test_http_server_rest_sse_auth_and_resume(self) -> None:
        @tool(description="Wipe cache.", dangerous=True)
        def wipe_cache() -> str:
            return "cache_wiped"

        provider = MockProvider(
            scripted_responses=[
                ModelResponse(tool_calls=[ToolCall(id="1", name="wipe_cache", arguments={})]),
                ModelResponse(content="Approved and wiped."),
            ]
        )
        store = MemorySessionStore()
        runner = AgentRunner(
            provider=provider,
            tools=ToolRegistry([wipe_cache]),
            system_prompt="sys",
            hooks=[PolicyHook(require_approval_for_dangerous=True)],
            session_store=store,
            trace_dir=None,
        )
        server = HarnessHTTPServer(runner, host="127.0.0.1", port=0, api_key="srv-token")
        host, port = server.start_background()
        base = f"http://{host}:{port}"
        try:
            with urllib_request.urlopen(f"{base}/healthz", timeout=5) as resp:
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["version"], __version__)

            unauth_req = urllib_request.Request(
                f"{base}/v1/runs", data=b'{"prompt":"hi"}', headers={"Content-Type": "application/json"}, method="POST"
            )
            with self.assertRaises(urllib_error.HTTPError) as ctx_err:
                urllib_request.urlopen(unauth_req, timeout=5)
            self.assertEqual(ctx_err.exception.code, 401)

            auth_headers = {"Content-Type": "application/json", "Authorization": "Bearer srv-token"}
            run_req = urllib_request.Request(
                f"{base}/v1/runs",
                data=json.dumps({"prompt": "wipe it", "session_id": "http-sess-1"}).encode("utf-8"),
                headers=auth_headers,
                method="POST",
            )
            with urllib_request.urlopen(run_req, timeout=5) as resp:
                run_data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(run_data["stopped_reason"], "waiting_approval")

            res_req = urllib_request.Request(
                f"{base}/v1/sessions/http-sess-1/resume",
                data=b'{"approved": true}',
                headers=auth_headers,
                method="POST",
            )
            with urllib_request.urlopen(res_req, timeout=5) as resp:
                resumed_data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resumed_data["stopped_reason"], "completed")
            self.assertEqual(resumed_data["final_output"], "Approved and wiped.")

            runner.provider = MockProvider(scripted_responses=[ModelResponse(content="Streamed over HTTP")])
            sse_req = urllib_request.Request(
                f"{base}/v1/runs/stream", data=b'{"prompt": "stream me"}', headers=auth_headers, method="POST"
            )
            with urllib_request.urlopen(sse_req, timeout=5) as resp:
                sse_body = resp.read().decode("utf-8")
            self.assertIn("event: text_delta", sse_body)
            self.assertIn("event: run_end", sse_body)
            self.assertIn("Streamed over HTTP", sse_body)
        finally:
            server.stop()

    def test_http_server_cross_tenant_session_isolation_403(self) -> None:
        @tool(description="Dangerous.", dangerous=True)
        def danger() -> str:
            return "ok"

        provider = MockProvider(
            scripted_responses=[
                ModelResponse(tool_calls=[ToolCall(id="1", name="danger", arguments={})]),
                ModelResponse(content="done"),
            ]
        )
        store = MemorySessionStore()
        runner = AgentRunner(
            provider=provider,
            tools=ToolRegistry([danger]),
            system_prompt="sys",
            hooks=[PolicyHook(require_approval_for_dangerous=True)],
            session_store=store,
            trace_dir=None,
        )
        server = HarnessHTTPServer(runner, host="127.0.0.1", port=0)
        host, port = server.start_background()
        base = f"http://{host}:{port}"
        try:
            # Tenant A creates waiting_approval session
            req_a = urllib_request.Request(
                f"{base}/v1/runs",
                data=json.dumps({
                    "prompt": "run",
                    "session_id": "sess-a",
                    "context": {"tenant_id": "tenant-a", "user_id": "ua"},
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib_request.urlopen(req_a, timeout=5) as resp:
                self.assertEqual(json.loads(resp.read().decode("utf-8"))["stopped_reason"], "waiting_approval")

            # Tenant B tries to reuse sess-a via /v1/runs -> 403
            req_b_run = urllib_request.Request(
                f"{base}/v1/runs",
                data=json.dumps({
                    "prompt": "hijack",
                    "session_id": "sess-a",
                    "context": {"tenant_id": "tenant-b", "user_id": "ub"},
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib_error.HTTPError) as err1:
                urllib_request.urlopen(req_b_run, timeout=5)
            self.assertEqual(err1.exception.code, 403)

            # Tenant B tries to approve sess-a via /resume -> 403
            req_b_resume = urllib_request.Request(
                f"{base}/v1/sessions/sess-a/resume",
                data=json.dumps({"approved": True, "context": {"tenant_id": "tenant-b"}}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib_error.HTTPError) as err2:
                urllib_request.urlopen(req_b_resume, timeout=5)
            self.assertEqual(err2.exception.code, 403)
        finally:
            server.stop()

    def test_http_server_payload_limit_413_error_500_and_ops_endpoints(self) -> None:
        fail_delivery = {"fail": True}

        def maybe_fail(_res):
            if fail_delivery["fail"]:
                raise RuntimeError("sink down")
            return "recovered"

        with tempfile.TemporaryDirectory() as tmp:
            dlq = FileDeadLetterStore(Path(tmp) / "dlq")
            pipeline = DeliveryPipeline([CallbackOutputSink(maybe_fail, name="cb")], dead_letter_store=dlq)
            qm = QuotaManager(default_rule=QuotaRule(max_requests_per_minute=20))
            runner = AgentRunner(
                provider=MockProvider(scripted_responses=[ModelResponse(content="ok")]),
                tools=ToolRegistry(),
                system_prompt="sys",
                output_sinks=pipeline,
                quota_manager=qm,
                trace_dir=None,
            )
            server = HarnessHTTPServer(runner, host="127.0.0.1", port=0, max_body_bytes=128)
            host, port = server.start_background()
            base = f"http://{host}:{port}"
            try:
                # 1. Payload > 128 bytes -> 413
                big_req = urllib_request.Request(
                    f"{base}/v1/runs",
                    data=json.dumps({"prompt": "x" * 300}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib_error.HTTPError) as err_413:
                    urllib_request.urlopen(big_req, timeout=5)
                self.assertEqual(err_413.exception.code, 413)

                # 2. Normal run fails delivery -> enters DLQ
                ok_req = urllib_request.Request(
                    f"{base}/v1/runs",
                    data=json.dumps({"prompt": "hi", "context": {"tenant_id": "t-ops"}}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib_request.urlopen(ok_req, timeout=5) as resp:
                    self.assertEqual(json.loads(resp.read().decode("utf-8"))["stopped_reason"], "completed")
                self.assertEqual(len(dlq.list_entries()), 1)

                # 3. GET /metrics exposes Prometheus metrics & DLQ gauge = 1
                with urllib_request.urlopen(f"{base}/metrics", timeout=5) as resp:
                    metrics_txt = resp.read().decode("utf-8")
                self.assertIn("agent_harness_runs_total 1", metrics_txt)
                self.assertIn("agent_harness_dlq_pending 1", metrics_txt)

                # 4. GET /v1/quotas/t-ops returns live snapshot
                with urllib_request.urlopen(f"{base}/v1/quotas/t-ops", timeout=5) as resp:
                    q_snap = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(q_snap["tenant_id"], "t-ops")
                self.assertEqual(q_snap["requests_last_minute"], 1)

                # 5. POST /v1/dlq/retry replays and clears DLQ
                fail_delivery["fail"] = False
                dlq_req = urllib_request.Request(f"{base}/v1/dlq/retry", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
                with urllib_request.urlopen(dlq_req, timeout=5) as resp:
                    dlq_resp = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(dlq_resp["replayed"], 1)
                self.assertTrue(dlq_resp["receipts"][0]["ok"])
                self.assertEqual(len(dlq.list_entries()), 0)

                # 6. Unhandled internal error -> 500 JSON
                def _boom(*_a, **_kw):
                    raise RuntimeError("unexpected crash")

                runner.run = _boom  # type: ignore[method-assign]
                boom_req = urllib_request.Request(
                    f"{base}/v1/runs", data=b'{"prompt":"crash"}', headers={"Content-Type": "application/json"}, method="POST"
                )
                with self.assertRaises(urllib_error.HTTPError) as err_500:
                    urllib_request.urlopen(boom_req, timeout=5)
                self.assertEqual(err_500.exception.code, 500)
                self.assertIn("unexpected crash", err_500.exception.read().decode("utf-8"))
            finally:
                server.stop()

    def test_http_server_concurrency_backpressure_429(self) -> None:
        entered = threading.Event()
        release = threading.Event()

        class BlockingProvider(MockProvider):
            def generate(self, messages, tools):
                entered.set()
                release.wait(timeout=3.0)
                return ModelResponse(content="unblocked")

        runner = AgentRunner(provider=BlockingProvider(), tools=ToolRegistry(), system_prompt="sys", trace_dir=None)
        server = HarnessHTTPServer(runner, host="127.0.0.1", port=0, max_concurrent_runs=1)
        host, port = server.start_background()
        base = f"http://{host}:{port}"
        try:
            def _first_call():
                req = urllib_request.Request(
                    f"{base}/v1/runs", data=b'{"prompt":"hold"}', headers={"Content-Type": "application/json"}, method="POST"
                )
                with urllib_request.urlopen(req, timeout=5) as resp:
                    return json.loads(resp.read().decode("utf-8"))

            t = threading.Thread(target=_first_call, daemon=True)
            t.start()
            self.assertTrue(entered.wait(timeout=2.0))

            # Second overlapping request must receive 429 with Retry-After: 1
            second_req = urllib_request.Request(
                f"{base}/v1/runs", data=b'{"prompt":"overflow"}', headers={"Content-Type": "application/json"}, method="POST"
            )
            with self.assertRaises(urllib_error.HTTPError) as err_429:
                urllib_request.urlopen(second_req, timeout=5)
            self.assertEqual(err_429.exception.code, 429)
            self.assertEqual(err_429.exception.headers.get("Retry-After"), "1")

            release.set()
            t.join(timeout=3.0)

            with urllib_request.urlopen(f"{base}/metrics", timeout=5) as resp:
                metrics_txt = resp.read().decode("utf-8")
            self.assertIn("agent_harness_rejected_concurrency_total 1", metrics_txt)
        finally:
            release.set()
            server.stop()

    def test_http_server_request_id_propagation_and_timeout_config(self) -> None:
        runner = AgentRunner(
            provider=MockProvider(scripted_responses=[ModelResponse(content="one"), ModelResponse(content="two")]),
            tools=ToolRegistry(),
            system_prompt="sys",
            trace_dir=None,
        )
        server = HarnessHTTPServer(runner, host="127.0.0.1", port=0, request_timeout_s=15.0)
        self.assertEqual(server.request_timeout_s, 15.0)
        host, port = server.start_background()
        base = f"http://{host}:{port}"
        try:
            req = urllib_request.Request(
                f"{base}/v1/runs",
                data=b'{"prompt":"hi"}',
                headers={"Content-Type": "application/json", "X-Request-ID": "req-trace-123"},
                method="POST",
            )
            with urllib_request.urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.headers.get("X-Request-ID"), "req-trace-123")
                body = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(body["context"]["trace_id"], "req-trace-123")

            sse_req = urllib_request.Request(
                f"{base}/v1/runs/stream",
                data=b'{"prompt":"stream"}',
                headers={"Content-Type": "application/json", "X-Request-ID": "req-sse-456"},
                method="POST",
            )
            with urllib_request.urlopen(sse_req, timeout=5) as resp:
                self.assertEqual(resp.headers.get("X-Request-ID"), "req-sse-456")
                sse_txt = resp.read().decode("utf-8")
            self.assertIn("req-sse-456", sse_txt)
        finally:
            server.stop()


if __name__ == "__main__":
    unittest.main()
