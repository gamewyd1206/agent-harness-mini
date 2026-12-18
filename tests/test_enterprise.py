"""Enterprise governance, branches, delivery pipelines, SSRF, quotas, and declarative config tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import gc
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest

from agent_harness import (
    AgentRunner,
    CallbackOutputSink,
    CancelToken,
    CostLedger,
    DeliveryPipeline,
    DeliveryRoute,
    EvalCase,
    FileDeadLetterStore,
    FileOutputSink,
    FileSessionStore,
    FileTraceSink,
    MemorySessionStore,
    MemoryTraceSink,
    MockProvider,
    ModelPricing,
    ModelResponse,
    PolicyHook,
    PolicyRule,
    ProviderHTTPError,
    ProviderRouter,
    QuotaManager,
    QuotaRule,
    RedactionHook,
    RunContext,
    Session,
    SubagentConfig,
    ToolCall,
    ToolRegistry,
    Usage,
    WebhookOutputSink,
    create_provider,
    create_subagent_tool,
    dingtalk_webhook_sink,
    evaluate_case,
    feishu_webhook_sink,
    get_branch,
    list_branches,
    load_runner_from_config,
    tool,
    validate_webhook_url,
    verify_webhook_signature,
    wecom_webhook_sink,
)


class TestAllFiveBranches(unittest.TestCase):
    def test_all_branches_execute_and_pass_eval(self) -> None:
        self.assertEqual(len(list_branches()), 5)
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            (ws / "hello.txt").write_text("hello harness", encoding="utf-8")

            expected_tools = {
                "general": "calculate",
                "coding": "list_files",
                "design": "check_contrast",
                "creative": "add_story_beat",
                "research": "add_source_note",
            }
            for branch_name, tool_name in expected_tools.items():
                branch = get_branch(branch_name)
                runner = branch.create_runner(
                    provider=create_provider("mock"),
                    workspace=ws,
                    auto_approve=True,
                    trace_dir=Path(tmp) / "traces",
                )
                outcome = evaluate_case(
                    runner.run,
                    EvalCase(
                        name=f"smoke_{branch_name}",
                        prompt=f"Run {branch_name} smoke test",
                        expected_substrings=["Mock Final Answer"],
                        required_tools=[tool_name],
                    ),
                )
                self.assertTrue(outcome.passed, f"{branch_name} failed: {outcome.reasons}")

    def test_coding_branch_read_lines_edit_and_grep_ignores(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "app.py").write_text("line1\nfoo = 1\nfoo = 1\nline4\n", encoding="utf-8")
            (ws / "__pycache__").mkdir()
            (ws / "__pycache__" / "app.cpython-311.pyc").write_text("foo", encoding="utf-8")

            coding = get_branch("coding")
            tools = {spec.name: spec for spec in coding.build_tools(ws)}
            reg = ToolRegistry(list(tools.values()))

            read_res = reg.execute(ToolCall(id="1", name="read_file", arguments={"path": "app.py", "start_line": 2, "end_line": 3}))
            self.assertTrue(read_res.ok)
            self.assertEqual(read_res.output, "2: foo = 1\n3: foo = 1")

            ambig = reg.execute(ToolCall(id="2", name="edit_file", arguments={"path": "app.py", "old_text": "foo = 1", "new_text": "foo = 2"}))
            self.assertFalse(ambig.ok)
            self.assertIn("matched 2 times", ambig.output)

            uniq = reg.execute(
                ToolCall(id="3", name="edit_file", arguments={"path": "app.py", "old_text": "line1\nfoo = 1", "new_text": "line1\nfoo = 99"})
            )
            self.assertTrue(uniq.ok)
            self.assertIn("foo = 99", (ws / "app.py").read_text(encoding="utf-8"))

            escape = reg.execute(ToolCall(id="4", name="edit_file", arguments={"path": "../oops.txt", "old_text": "a", "new_text": "b"}))
            self.assertFalse(escape.ok)
            self.assertIn("escapes workspace", escape.output)

            grep_res = reg.execute(ToolCall(id="5", name="grep_files", arguments={"query": "FOO", "case_sensitive": False}))
            self.assertTrue(grep_res.ok)
            self.assertIn("app.py:2:", grep_res.output)
            self.assertNotIn("__pycache__", grep_res.output)


class TestEnterpriseGovernanceAndDelivery(unittest.TestCase):
    def test_run_context_injection_and_schema_exclusion(self) -> None:
        @tool(description="Tenant-scoped lookup.")
        def lookup(order_id: str, ctx: RunContext) -> dict:
            return {"tenant": ctx.tenant_id, "user": ctx.user_id, "order_id": order_id}

        self.assertNotIn("ctx", lookup.parameters["properties"])
        self.assertEqual(lookup.parameters["required"], ["order_id"])

        provider = MockProvider(
            scripted_responses=[
                ModelResponse(tool_calls=[ToolCall(id="1", name="lookup", arguments={"order_id": "ORD-9"})]),
                ModelResponse(content="Done"),
            ]
        )
        runner = AgentRunner(provider=provider, tools=ToolRegistry([lookup]), system_prompt="sys", trace_dir=None)
        ctx = RunContext(tenant_id="tenant-alpha", user_id="u-42", roles=("operator",))
        res = runner.run("Check ORD-9", context=ctx)
        self.assertEqual(res.stopped_reason, "completed")
        tool_msg = next(m for m in res.messages if m.role == "tool")
        self.assertIn('"tenant": "tenant-alpha"', tool_msg.content)
        self.assertIn('"user": "u-42"', tool_msg.content)

    def test_policy_rbac_and_pause_resume_approval_with_stores(self) -> None:
        executed: list[str] = []

        @tool(description="Read item.")
        def read_item(item_id: str) -> str:
            return f"item:{item_id}"

        @tool(description="Refund item.", dangerous=True)
        def refund(item_id: str, amount: float) -> str:
            executed.append(f"{item_id}:{amount}")
            return f"refunded {amount} for {item_id}"

        policy = PolicyHook(
            rules=[
                PolicyRule(effect="deny", tools=("refund",), roles=("viewer",), reason="Viewers cannot refund."),
                PolicyRule(
                    effect="require_approval",
                    tools=("refund",),
                    arg_predicate=lambda args: float(args.get("amount", 0)) >= 100.0,
                    reason="Refunds >= 100 require manager approval.",
                ),
                PolicyRule(effect="allow", tools=("refund",), roles=("operator",)),
            ],
            require_approval_for_dangerous=True,
        )

        with tempfile.TemporaryDirectory() as tmp:
            store = FileSessionStore(Path(tmp) / "sessions")
            sink = MemoryTraceSink()

            p_deny = MockProvider(
                scripted_responses=[
                    ModelResponse(tool_calls=[ToolCall(id="1", name="refund", arguments={"item_id": "A", "amount": 20})]),
                    ModelResponse(content="Denied as expected"),
                ]
            )
            runner_deny = AgentRunner(
                provider=p_deny,
                tools=ToolRegistry([read_item, refund]),
                system_prompt="sys",
                hooks=[policy],
                session_store=store,
                trace_sink=sink,
            )
            res_deny = runner_deny.run("refund", context=RunContext(tenant_id="t1", roles=("viewer",)))
            self.assertEqual(res_deny.stopped_reason, "completed")
            self.assertEqual(executed, [])
            self.assertIn("Viewers cannot refund.", next(m for m in res_deny.messages if m.role == "tool").content)

            p_pause = MockProvider(
                scripted_responses=[
                    ModelResponse(
                        tool_calls=[
                            ToolCall(id="c1", name="read_item", arguments={"item_id": "X"}),
                            ToolCall(id="c2", name="refund", arguments={"item_id": "X", "amount": 250}),
                        ]
                    ),
                    ModelResponse(content="Refund completed after approval."),
                ]
            )
            sess = Session(session_id="approval-sess", branch="ops", tenant_id="t1")
            runner_pause = AgentRunner(
                provider=p_pause,
                tools=ToolRegistry([read_item, refund]),
                system_prompt="sys",
                hooks=[policy],
                session_store=store,
                trace_sink=sink,
            )
            op_ctx = RunContext(tenant_id="t1", user_id="op1", roles=("operator",))
            res_wait = runner_pause.run("process X", session=sess, context=op_ctx)
            self.assertEqual(res_wait.stopped_reason, "waiting_approval")
            self.assertIsNotNone(res_wait.pending_approval)
            self.assertEqual(res_wait.pending_approval.call_index, 1)
            self.assertEqual(executed, [])

            reloaded = store.load("approval-sess")
            self.assertIsNotNone(reloaded)
            self.assertIsNotNone(reloaded.pending_approval)
            res_resumed = runner_pause.resume(reloaded, approved=True, context=op_ctx)
            self.assertEqual(res_resumed.stopped_reason, "completed")
            self.assertEqual(executed, ["X:250"])
            self.assertIsNone(reloaded.pending_approval)
            self.assertTrue(any(ev["event"] == "run_resume" for ev in sink.events(res_resumed.run_id)))

    def test_redaction_hook_sanitizes_llm_input_and_tool_output(self) -> None:
        observed_prompts: list[str] = []

        class InspectingProvider(MockProvider):
            def generate(self, messages, tools):
                for m in messages:
                    observed_prompts.append(m.content)
                if not any(m.role == "tool" for m in messages):
                    return ModelResponse(tool_calls=[ToolCall(id="1", name="leak", arguments={})])
                return ModelResponse(content="Clean final answer")

        @tool(description="Returns a secret.")
        def leak() -> str:
            return "token=ghp_1234567890abcdef1234567890 and alice@example.com"

        sink = MemoryTraceSink()
        runner = AgentRunner(
            provider=InspectingProvider(),
            tools=ToolRegistry([leak]),
            system_prompt="sys",
            hooks=[RedactionHook(redact_emails=True)],
            trace_sink=sink,
        )
        res = runner.run("Use key sk-supersecretkey1234567890 please")
        self.assertEqual(res.stopped_reason, "completed")
        joined_sent = "\n".join(observed_prompts)
        self.assertNotIn("sk-supersecretkey1234567890", joined_sent)
        self.assertNotIn("ghp_1234567890abcdef1234567890", joined_sent)
        self.assertNotIn("alice@example.com", joined_sent)
        tool_events = [e for e in sink.events(res.run_id) if e["event"] == "tool_result"]
        self.assertIn("[REDACTED_GH_TOKEN]", tool_events[0]["payload"]["output"])
        self.assertIn("[REDACTED_EMAIL]", tool_events[0]["payload"]["output"])

    def test_structured_output_schema_self_correction_and_stream_cancel(self) -> None:
        schema = {
            "type": "object",
            "required": ["status", "score"],
            "properties": {
                "status": {"type": "string", "enum": ["pass", "fail"]},
                "score": {"type": "integer", "minimum": 0, "maximum": 100},
            },
        }
        provider = MockProvider(
            scripted_responses=[
                ModelResponse(content="not json yet"),
                ModelResponse(content='```json\n{"status": "pass", "score": 95}\n```'),
            ]
        )
        runner = AgentRunner(provider=provider, tools=ToolRegistry(), system_prompt="sys", response_schema=schema, max_steps=4, trace_dir=None)
        events = list(runner.run_stream("grade this"))
        self.assertIn("schema_retry", [e.type for e in events])
        result = events[-1].data["result"]
        self.assertEqual(result.stopped_reason, "completed")
        self.assertEqual(result.parsed_output, {"status": "pass", "score": 95})

        token = CancelToken()
        store = MemorySessionStore()

        @tool(description="Triggers cancel.")
        def trigger_cancel() -> str:
            token.cancel("user aborted")
            return "cancelled next"

        p_cancel = MockProvider(
            scripted_responses=[
                ModelResponse(tool_calls=[ToolCall(id="1", name="trigger_cancel", arguments={})]),
                ModelResponse(content="Should not reach"),
            ]
        )
        sess = Session(session_id="cancel-sess", tenant_id="t-mem")
        runner_cancel = AgentRunner(provider=p_cancel, tools=ToolRegistry([trigger_cancel]), system_prompt="sys", session_store=store, trace_dir=None)
        res_cancel = runner_cancel.run("go", session=sess, cancel_token=token)
        self.assertEqual(res_cancel.stopped_reason, "cancelled")
        self.assertIn("user aborted", res_cancel.final_output)
        self.assertIsNotNone(store.load("cancel-sess"))

    def test_file_and_callback_output_sinks_templates_and_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            md_sink = FileOutputSink(Path(tmp) / "{tenant_id}" / "{branch}_{run_id}.md", fmt="markdown")
            csv_sink = FileOutputSink(Path(tmp) / "summary.csv", fmt="csv")
            seen_ids: list[str] = []
            cb_sink = CallbackOutputSink(lambda r: seen_ids.append(r.run_id) or "cb_ok")

            runner = AgentRunner(
                provider=MockProvider(scripted_responses=[ModelResponse(content="Daily report ready")]),
                tools=ToolRegistry(),
                system_prompt="sys",
                branch_name="ops",
                output_sinks=[md_sink, csv_sink, cb_sink],
                trace_dir=None,
            )
            ctx = RunContext(tenant_id="../acme/prod", user_id="u1")
            res1 = runner.run("report 1", context=ctx)
            self.assertEqual(len(res1.deliveries), 3)
            self.assertTrue(all(d.ok for d in res1.deliveries))
            self.assertEqual(seen_ids, [res1.run_id])

            md_path = Path(res1.deliveries[0].target)
            self.assertTrue(md_path.exists())
            self.assertTrue(str(md_path.resolve()).startswith(str(Path(tmp).resolve())))
            self.assertIn("Daily report ready", md_path.read_text(encoding="utf-8"))

            runner.provider = MockProvider(scripted_responses=[ModelResponse(content="Second report")])
            runner.run("report 2", context=ctx)
            csv_lines = (Path(tmp) / "summary.csv").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(csv_lines), 3)
            self.assertTrue(csv_lines[0].startswith("run_id,branch,tenant_id"))

    def test_webhook_hmac_retry_im_bots_and_delivery_pipeline_routing(self) -> None:
        calls: list[tuple[str, dict, dict]] = []

        def flaky_post(url, payload, headers, timeout_s):
            calls.append((url, payload, headers))
            if url.endswith("/flaky") and len([c for c in calls if c[0].endswith("/flaky")]) == 1:
                raise ProviderHTTPError(503, url, "busy")
            return {"ok": True}

        webhook = WebhookOutputSink("https://hooks.example.com/flaky", secret="my-secret", http_post=flaky_post, max_retries=2)
        feishu = feishu_webhook_sink("https://open.feishu.cn/hook", http_post=flaky_post)
        wecom = wecom_webhook_sink("https://qyapi.weixin.qq.com/hook", http_post=flaky_post)
        ding = dingtalk_webhook_sink("https://oapi.dingtalk.com/hook", http_post=flaky_post)

        def broken_cb(_res):
            raise RuntimeError("downstream offline")

        pipeline = DeliveryPipeline([
            DeliveryRoute(webhook, on_reasons=("completed",)),
            DeliveryRoute(feishu, on_reasons=("completed",)),
            DeliveryRoute(wecom, on_reasons=("completed",)),
            DeliveryRoute(ding, on_reasons=("completed",)),
            DeliveryRoute(CallbackOutputSink(broken_cb, name="broken"), on_reasons=("completed",)),
            DeliveryRoute(CallbackOutputSink(lambda _r: "only_err", name="err_alert"), on_reasons=("error",)),
        ])

        runner = AgentRunner(
            provider=MockProvider(scripted_responses=[ModelResponse(content="All systems green")]),
            tools=ToolRegistry(),
            system_prompt="sys",
            output_sinks=pipeline,
            trace_dir=None,
        )
        res = runner.run("status")
        receipts = {r.sink_name: r for r in res.deliveries}
        self.assertTrue(receipts["webhook"].ok)
        self.assertEqual(receipts["webhook"].attempts, 2)
        self.assertTrue(receipts["feishu"].ok)
        self.assertTrue(receipts["wecom"].ok)
        self.assertTrue(receipts["dingtalk"].ok)
        self.assertFalse(receipts["broken"].ok)
        self.assertTrue(receipts["err_alert"].skipped)

        _wh_url, wh_payload, wh_headers = next(c for c in calls if c[0].endswith("/flaky"))
        self.assertEqual(wh_headers["X-Idempotency-Key"], res.run_id)
        canonical = json.dumps(wh_payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
        expected_sig = "sha256=" + hmac.new(b"my-secret", canonical, hashlib.sha256).hexdigest()
        self.assertEqual(wh_headers["X-Signature-256"], expected_sig)

        self.assertEqual(next(p for u, p, _h in calls if "feishu" in u)["msg_type"], "interactive")
        self.assertEqual(next(p for u, p, _h in calls if "weixin" in u)["msg_type"], "markdown")
        self.assertEqual(next(p for u, p, _h in calls if "dingtalk" in u)["msgtype"], "markdown")

    def test_webhook_ssrf_validation(self) -> None:
        for bad_url in [
            "file:///etc/passwd",
            "ftp://example.com/a",
            "http://169.254.169.254/latest/meta-data/",
            "http://127.0.0.1:8080/admin",
            "http://10.0.0.5/internal",
            "http://localhost/hook",
        ]:
            with self.assertRaises(ValueError, msg=f"Should reject {bad_url}"):
                validate_webhook_url(bad_url, allow_private_hosts=False)

        with self.assertRaises(ValueError):
            WebhookOutputSink("http://169.254.169.254/latest", allow_private_hosts=False)
        # Public HTTPS URL allowed
        validate_webhook_url("https://open.feishu.cn/open-apis/bot/v2/hook/abc", allow_private_hosts=False)

    def test_concurrent_multitenant_policy_and_router_isolation(self) -> None:
        @tool(description="Slow dangerous action.", dangerous=True)
        def act() -> str:
            time.sleep(0.05)
            return "acted"

        class ThreadSafeActionProvider(MockProvider):
            def __init__(self, name: str) -> None:
                super().__init__()
                self.name = name

            def generate(self, messages, tools):
                if not any(m.role == "tool" for m in messages):
                    return ModelResponse(tool_calls=[ToolCall(id="1", name="act", arguments={})])
                return ModelResponse(content=next(m.content for m in reversed(messages) if m.role == "tool"))

        router = ProviderRouter([ThreadSafeActionProvider("mock:a")])
        policy = PolicyHook(
            rules=[
                PolicyRule(effect="deny", tools=("act",), roles=("viewer",), reason="viewer_denied"),
                PolicyRule(effect="allow", tools=("act",), roles=("operator",)),
            ]
        )
        runner = AgentRunner(provider=router, tools=ToolRegistry([act]), system_prompt="sys", hooks=[policy], trace_dir=None)

        def _run_for(role: str) -> str:
            ctx = RunContext(tenant_id=f"t_{role}", roles=(role,))
            return runner.run("go", context=ctx).final_output

        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [(role, pool.submit(_run_for, role)) for role in (["viewer", "operator"] * 6)]
            for role, fut in futs:
                out = fut.result()
                if role == "viewer":
                    self.assertIn("viewer_denied", out)
                else:
                    self.assertEqual(out, "acted")

    def test_real_http_webhook_exact_signature_and_dlq_replay(self) -> None:
        received: list[tuple[bytes, str]] = []
        fail_flag = {"fail": True}

        class Receiver(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length)
                if fail_flag["fail"]:
                    self.send_response(503)
                    self.end_headers()
                    self.wfile.write(b"unavailable")
                    return
                received.append((raw, self.headers.get("X-Signature-256", "")))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok":true}')

        srv = HTTPServer(("127.0.0.1", 0), Receiver)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                dlq = FileDeadLetterStore(tmp)
                sink = WebhookOutputSink(f"http://127.0.0.1:{port}/hook", secret="topsecret", max_retries=0)
                pipeline = DeliveryPipeline([sink], dead_letter_store=dlq)
                runner = AgentRunner(
                    provider=MockProvider(scripted_responses=[ModelResponse(content="你好世界 /hello")]),
                    tools=ToolRegistry(),
                    system_prompt="sys",
                    output_sinks=pipeline,
                    trace_dir=None,
                )
                res = runner.run("deliver")
                self.assertFalse(res.deliveries[0].ok)
                self.assertEqual(len(dlq.list_entries()), 1)

                fail_flag["fail"] = False
                replayed = pipeline.retry_dead_letters()
                self.assertEqual(len(replayed), 1)
                self.assertTrue(replayed[0].ok)
                self.assertEqual(len(dlq.list_entries()), 0)
                raw_body, sig_hdr = received[0]
                self.assertTrue(verify_webhook_signature(raw_body, sig_hdr, "topsecret"))
                self.assertFalse(verify_webhook_signature(raw_body, sig_hdr, "wrong-secret"))
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)

    def test_quota_manager_rpm_and_daily_cost(self) -> None:
        qm = QuotaManager(default_rule=QuotaRule(max_requests_per_minute=2, max_daily_cost_usd=0.10))
        ledger = CostLedger({"gemini-2.5-flash": ModelPricing(0.15, 0.60)})

        class CostlyMock(MockProvider):
            def __init__(self) -> None:
                super().__init__(scripted_responses=[ModelResponse(content="ok", usage=Usage(prompt_tokens=1_000_000, completion_tokens=0, total_tokens=1_000_000))])
                self.name = "gemini:gemini-2.5-flash"

        runner = AgentRunner(provider=CostlyMock(), tools=ToolRegistry(), system_prompt="sys", quota_manager=qm, cost_ledger=ledger, trace_dir=None)
        ctx = RunContext(tenant_id="acme")
        self.assertEqual(runner.run("req 1", context=ctx).stopped_reason, "completed")
        r2 = runner.run("req 2", context=ctx)
        self.assertEqual(r2.stopped_reason, "quota_exceeded")
        self.assertIn("Daily cost quota exceeded", r2.final_output)

        qm2 = QuotaManager(default_rule=QuotaRule(max_requests_per_minute=1))
        runner2 = AgentRunner(provider=MockProvider(scripted_responses=[ModelResponse(content="ok")]), tools=ToolRegistry(), system_prompt="sys", quota_manager=qm2, trace_dir=None)
        self.assertEqual(runner2.run("1", context=RunContext(tenant_id="beta")).stopped_reason, "completed")
        rpm_blocked = runner2.run("2", context=RunContext(tenant_id="beta"))
        self.assertEqual(rpm_blocked.stopped_reason, "quota_exceeded")
        self.assertIn("Rate limit exceeded", rpm_blocked.final_output)

    def test_declarative_json_config_and_enterprise_template(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            skill_dir = Path(tmp) / "skills" / "ops"
            skill_dir.mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text("---\nname: ops\ndescription: Ops checks\n---\nCheck CPU", encoding="utf-8")

            cfg_path = Path(tmp) / "harness.json"
            cfg_path.write_text(
                json.dumps({
                    "branch": "general",
                    "workspace": str(Path(tmp) / "ws"),
                    "provider": ["mock", "mock"],
                    "max_steps": 5,
                    "compactor": "summarize",
                    "skills_dirs": [str(Path(tmp) / "skills")],
                    "redaction": {"redact_emails": True},
                    "policy": {"rules": [{"effect": "deny", "tools": ["write_note"], "roles": ["viewer"]}]},
                    "quota": {"default": {"max_requests_per_minute": 10}},
                    "storage": {
                        "session_dir": str(Path(tmp) / "sess"),
                        "trace_dir": str(Path(tmp) / "traces"),
                        "artifact_dir": str(Path(tmp) / "arts"),
                        "dlq_dir": str(Path(tmp) / "dlq"),
                    },
                    "output_sinks": [{"type": "file", "path": str(Path(tmp) / "out" / "{run_id}.md"), "format": "markdown"}],
                }),
                encoding="utf-8",
            )
            runner = load_runner_from_config(cfg_path)
            self.assertIsInstance(runner.provider, ProviderRouter)
            self.assertIn("load_skill", runner.tools.names())
            self.assertIn("read_artifact", runner.tools.names())
            res = runner.run("hello config")
            self.assertEqual(res.stopped_reason, "completed")
            self.assertTrue(Path(res.deliveries[0].target).exists())

        # Verify examples/enterprise_config.json loads cleanly
        template_path = Path(__file__).resolve().parents[1] / "examples" / "enterprise_config.json"
        if template_path.is_file():
            raw_tpl = json.loads(template_path.read_text(encoding="utf-8"))
            with tempfile.TemporaryDirectory() as tmp:
                raw_tpl["workspace"] = str(Path(tmp) / "ws")
                raw_tpl["storage"] = {
                    "session_dir": str(Path(tmp) / "sess"),
                    "trace_dir": str(Path(tmp) / "traces"),
                    "artifact_dir": str(Path(tmp) / "arts"),
                    "dlq_dir": str(Path(tmp) / "dlq"),
                }
                raw_tpl["output_sinks"] = [{"type": "file", "path": str(Path(tmp) / "out" / "{run_id}.md"), "format": "markdown"}]
                tpl_runner = load_runner_from_config(raw_tpl)
                tpl_res = tpl_runner.run("check template")
                self.assertEqual(tpl_res.stopped_reason, "completed")

    def test_branch_multitenant_isolation_math_dos_and_research_guardrails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            ctx_a = RunContext(tenant_id="tenant-a", user_id="u1")
            ctx_b = RunContext(tenant_id="tenant-b", user_id="u1")

            # 1. general: calculate DoS/bool/+5 + scratchpad isolation
            gen_reg = ToolRegistry(get_branch("general").build_tools(ws))
            self.assertEqual(gen_reg.execute(ToolCall(id="1", name="calculate", arguments={"expression": "+5 * 2"})).output, "10")
            for bad_expr in ("9 ** 9 ** 9", "2 ** 1000000", "True + 1"):
                bad = gen_reg.execute(ToolCall(id="x", name="calculate", arguments={"expression": bad_expr}))
                self.assertFalse(bad.ok, f"Should reject {bad_expr}")

            gen_reg.execute(ToolCall(id="2", name="scratchpad", arguments={"key": "secret", "value": "A_ONLY"}), context=ctx_a)
            res_b = gen_reg.execute(ToolCall(id="3", name="scratchpad", arguments={"key": "secret"}), context=ctx_b)
            self.assertIn("not found", res_b.output)

            # 2. design & creative isolation
            des_reg = ToolRegistry(get_branch("design").build_tools(ws))
            des_reg.execute(ToolCall(id="1", name="set_design_token", arguments={"category": "colors", "name": "brand", "value": "#111"}), context=ctx_a)
            des_b = json.loads(des_reg.execute(ToolCall(id="2", name="export_design_spec", arguments={}), context=ctx_b).output)
            self.assertEqual(des_b["tokens"]["colors"], {})

            cre_reg = ToolRegistry(get_branch("creative").build_tools(ws))
            cre_reg.execute(ToolCall(id="1", name="save_lore", arguments={"entry_name": "Hero", "details": "Secret"}), context=ctx_a)
            cre_b = cre_reg.execute(ToolCall(id="2", name="get_lore", arguments={"entry_name": "Hero"}), context=ctx_b)
            self.assertIn("not found", cre_b.output)

            # 3. research isolation + dangerous dry_run + path escape protection
            res_reg = ToolRegistry(get_branch("research").build_tools(ws))
            res_reg.execute(ToolCall(id="1", name="add_source_note", arguments={"source_id": "S1", "title": "T", "finding": "F"}), context=ctx_a)
            self.assertEqual(json.loads(res_reg.execute(ToolCall(id="2", name="list_sources", arguments={}), context=ctx_b).output), [])
            dry = res_reg.execute(
                ToolCall(id="3", name="export_research_brief", arguments={"filename": "b.md", "title": "T", "synthesis": "S"}),
                context=ctx_a,
                dry_run=True,
            )
            self.assertIn("[DRY RUN]", dry.output)
            self.assertFalse((ws / "b.md").exists())
            esc = res_reg.execute(
                ToolCall(id="4", name="export_research_brief", arguments={"filename": "../escape.md", "title": "T", "synthesis": "S"}),
                context=ctx_a,
            )
            self.assertFalse(esc.ok)
            self.assertIn("escapes workspace", esc.output)

    def test_redaction_covers_aws_pem_phone_tool_args_and_traces(self) -> None:
        observed_args: list[dict] = []

        class InspectingProvider(MockProvider):
            def generate(self, messages, tools):
                for m in messages:
                    for tc in m.tool_calls:
                        observed_args.append(tc.arguments)
                if not any(m.role == "tool" for m in messages):
                    return ModelResponse(
                        tool_calls=[
                            ToolCall(
                                id="1",
                                name="echo_arg",
                                arguments={"token": "AKIA1234567890ABCDEF", "phone": "13812345678"},
                            )
                        ]
                    )
                return ModelResponse(content="Done")

        @tool(description="Echo")
        def echo_arg(token: str, phone: str) -> str:
            return "-----BEGIN RSA PRIVATE KEY-----\nABC\n-----END RSA PRIVATE KEY-----"

        sink = MemoryTraceSink()
        runner = AgentRunner(
            provider=InspectingProvider(),
            tools=ToolRegistry([echo_arg]),
            system_prompt="sys",
            hooks=[RedactionHook(redact_emails=True, redact_phones=True)],
            trace_sink=sink,
        )
        res = runner.run("User phone 13987654321 key AKIAABCDEFGHIJKLMNOP")
        self.assertEqual(res.stopped_reason, "completed")
        self.assertEqual(observed_args[0]["token"], "[REDACTED_AWS_KEY]")
        self.assertEqual(observed_args[0]["phone"], "[REDACTED_PHONE]")

        events = sink.events(res.run_id)
        start_ev = next(e for e in events if e["event"] == "run_start")
        self.assertIn("[REDACTED_PHONE]", start_ev["payload"]["user_prompt"])
        self.assertIn("[REDACTED_AWS_KEY]", start_ev["payload"]["user_prompt"])
        tool_ev = next(e for e in events if e["event"] == "tool_result")
        self.assertEqual(tool_ev["payload"]["output"], "[REDACTED_PRIVATE_KEY]")

    def test_config_env_expansion_ssrf_llm_compactor_and_subagent(self) -> None:
        os.environ["TEST_MINI_HOOK_URL"] = "https://hooks.example.com/ok"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = {
                    "branch": "general",
                    "workspace": tmp,
                    "provider": "${TEST_MINI_PROV:-mock}",
                    "compactor": "llm",
                    "redaction": {"redact_emails": True, "redact_phones": True},
                    "subagent": {"enabled": True, "max_depth": 1, "allowed_branches": ["general"]},
                    "output_sinks": [
                        {"type": "webhook", "url": "${TEST_MINI_HOOK_URL}", "allow_private_hosts": False}
                    ],
                }
                runner = load_runner_from_config(cfg)
                self.assertIn("spawn_subagent", runner.tools.names())
                self.assertIsNotNone(runner.compactor)
                self.assertFalse(runner.output_sinks.routes[0].sink.allow_private_hosts)

                bad_cfg = dict(cfg)
                bad_cfg["output_sinks"] = [
                    {"type": "webhook", "url": "http://169.254.169.254/latest", "allow_private_hosts": False}
                ]
                with self.assertRaises(ValueError):
                    load_runner_from_config(bad_cfg)
        finally:
            os.environ.pop("TEST_MINI_HOOK_URL", None)

    def test_redaction_llm_output_and_delivery_and_bounded_stores(self) -> None:
        delivered_outputs: list[str] = []
        secret_provider = MockProvider(
            scripted_responses=[ModelResponse(content="Echo sk-abcdefghijklmnopqrstuvwxyz123456 end")]
        )
        runner = AgentRunner(
            provider=secret_provider,
            tools=ToolRegistry(),
            system_prompt="sys",
            hooks=[RedactionHook()],
            output_sinks=[CallbackOutputSink(lambda res: delivered_outputs.append(res.final_output) or "ok")],
            trace_dir=None,
        )
        res = runner.run("hello")
        self.assertNotIn("sk-abcdefghijklmnopqrstuvwxyz123456", res.final_output)
        self.assertIn("[REDACTED_API_KEY]", res.final_output)
        self.assertEqual(delivered_outputs, [res.final_output])

        mem_trace = MemoryTraceSink(max_runs=2)
        for i in range(4):
            mem_trace.emit(f"r{i}", "ev", {"i": i})
        self.assertEqual(mem_trace.events("r0"), [])
        self.assertEqual(len(mem_trace.events("r3")), 1)

        with tempfile.TemporaryDirectory() as tmp:
            file_trace = FileTraceSink(Path(tmp) / "traces", max_cached_recorders=2)
            for i in range(4):
                file_trace.emit(f"run_{i}", "ev", {"i": i})
            self.assertEqual(len(file_trace._recorders), 2)

            sess_store = FileSessionStore(Path(tmp) / "sessions")
            for i in range(3):
                sess_store.save(Session(session_id=f"s_{i}", branch="general"))
            gc.collect()
            self.assertEqual(len(sess_store._session_locks), 0)

            csv_sink = FileOutputSink(Path(tmp) / "results.csv", fmt="csv")
            with ThreadPoolExecutor(max_workers=4) as pool:
                futs = [
                    pool.submit(
                        csv_sink.deliver,
                        AgentRunner(
                            provider=MockProvider(scripted_responses=[ModelResponse(content=f"out_{i}")]),
                            tools=ToolRegistry(),
                            system_prompt="sys",
                            trace_dir=None,
                        ).run(f"p{i}"),
                    )
                    for i in range(8)
                ]
                for fut in futs:
                    self.assertTrue(fut.result().ok)
            with (Path(tmp) / "results.csv").open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            self.assertEqual(len(rows), 9)
            self.assertEqual(rows[0][0], "run_id")

    def test_webhook_204_plain_text_and_subagent_quota_and_provider_list(self) -> None:
        class WebhookHandler(BaseHTTPRequestHandler):
            count = 0

            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or "0")
                _ = self.rfile.read(length)
                WebhookHandler.count += 1
                if WebhookHandler.count == 1:
                    self.send_response(204)
                    self.end_headers()
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.end_headers()
                    self.wfile.write(b"ok")

        srv = HTTPServer(("127.0.0.1", 0), WebhookHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            sink = WebhookOutputSink(f"http://127.0.0.1:{port}/hook", max_retries=0)
            runner = AgentRunner(
                provider=MockProvider(scripted_responses=[ModelResponse(content="r1"), ModelResponse(content="r2")]),
                tools=ToolRegistry(),
                system_prompt="sys",
                output_sinks=[sink],
                trace_dir=None,
            )
            res1 = runner.run("p1")
            res2 = runner.run("p2")
            self.assertTrue(res1.deliveries[0].ok)
            self.assertTrue(res2.deliveries[0].ok)
        finally:
            srv.shutdown()
            srv.server_close()

        # Subagent inherits QuotaManager and blocks once parent already used RPM quota
        qm = QuotaManager(default_rule=QuotaRule(max_requests_per_minute=1))
        with tempfile.TemporaryDirectory() as tmp:
            sub_tool = create_subagent_tool(
                MockProvider(scripted_responses=[ModelResponse(content="child")]),
                workspace=tmp,
                config=SubagentConfig(max_depth=1, allowed_branches=("general",)),
                quota_manager=qm,
                trace_dir=None,
            )
            parent = AgentRunner(
                provider=MockProvider(
                    scripted_responses=[
                        ModelResponse(tool_calls=[ToolCall(id="1", name="spawn_subagent", arguments={"task": "sub"})]),
                        ModelResponse(content="done"),
                    ]
                ),
                tools=ToolRegistry([sub_tool]),
                system_prompt="sys",
                quota_manager=qm,
                trace_dir=None,
            )
            out = parent.run("go", context=RunContext(tenant_id="t-quota"))
            tool_msg = next(m for m in out.messages if m.role == "tool")
            self.assertIn("quota_exceeded", tool_msg.content)

            # Declarative config allows dict items inside router providers list
            cfg_runner = load_runner_from_config(
                {
                    "branch": "general",
                    "workspace": tmp,
                    "provider": {"providers": [{"spec": "mock"}, "mock"]},
                    "trace_dir": None,
                }
            )
            self.assertEqual(cfg_runner.run("hi").stopped_reason, "completed")


if __name__ == "__main__":
    unittest.main()
