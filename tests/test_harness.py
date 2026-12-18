"""End-to-end and unit tests for agent-harness-mini."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Annotated, Literal
import unittest
from urllib import error as urllib_error, request as urllib_request

from agent_harness import (
    AgentRunner,
    AnthropicProvider,
    Attachment,
    CallbackOutputSink,
    CancelToken,
    ConfirmDangerousToolHook,
    ContextManager,
    CostLedger,
    DeliveryPipeline,
    DeliveryRoute,
    EvalCase,
    EvalReport,
    EvalSuite,
    Event,
    FileArtifactStore,
    FileDeadLetterStore,
    FileOutputSink,
    FileSessionStore,
    GeminiProvider,
    HarnessHTTPServer,
    MemoryArtifactStore,
    MemorySessionStore,
    MemoryTraceSink,
    Message,
    MockProvider,
    ModelPricing,
    ModelResponse,
    OpenAICompatProvider,
    PolicyHook,
    PolicyRule,
    ProviderHTTPError,
    ProviderRouter,
    QuotaManager,
    QuotaRule,
    RedactionHook,
    RunContext,
    Session,
    SkillRegistry,
    StdioMCPClient,
    SubagentConfig,
    SuiteCase,
    ToolCall,
    ToolRegistry,
    Usage,
    WebhookOutputSink,
    compare_reports,
    create_artifact_read_tool,
    create_provider,
    create_subagent_tool,
    dingtalk_webhook_sink,
    evaluate_case,
    feishu_webhook_sink,
    format_trace_summary,
    get_branch,
    list_branches,
    load_dotenv,
    load_runner_from_config,
    make_llm_compactor,
    summarize_messages,
    tool,
    truncate_output,
    verify_webhook_signature,
    wecom_webhook_sink,
)


class TestCoreAndTools(unittest.TestCase):
    def test_tool_schema_and_execution(self) -> None:
        @tool(description="Add two numbers.")
        def add(a: int, b: int = 1) -> int:
            return a + b

        self.assertEqual(add.parameters["required"], ["a"])
        self.assertEqual(add.parameters["properties"]["a"]["type"], "integer")
        self.assertEqual(add.parameters["properties"]["b"]["default"], 1)

        registry = ToolRegistry([add])
        res = registry.execute(ToolCall(id="c1", name="add", arguments={"a": 5, "b": 7}))
        self.assertTrue(res.ok)
        self.assertEqual(res.output, "12")

    def test_unknown_tool_and_error_isolation(self) -> None:
        @tool(description="Always fails.")
        def boom() -> str:
            raise ValueError("kaboom")

        registry = ToolRegistry([boom])
        err1 = registry.execute(ToolCall(id="c1", name="missing", arguments={}))
        self.assertFalse(err1.ok)
        self.assertIn("Unknown tool", err1.output)

        err2 = registry.execute(ToolCall(id="c2", name="boom", arguments={}))
        self.assertFalse(err2.ok)
        self.assertIn("kaboom", err2.output)

    def test_context_manager_trimming(self) -> None:
        ctx = ContextManager("System prompt", max_tokens=40)
        for i in range(10):
            ctx.add(Message(role="user", content=f"message number {i} " + ("x" * 60)))
        msgs = ctx.messages()
        self.assertEqual(msgs[0].role, "system")
        self.assertLess(len(msgs), 10)

    def test_runner_loop_detection_and_eval(self) -> None:
        @tool(description="Echo text.")
        def echo(text: str) -> str:
            return text

        repeating = MockProvider(
            scripted_responses=[
                ModelResponse(tool_calls=[ToolCall(id="1", name="echo", arguments={"text": "hi"})]),
                ModelResponse(tool_calls=[ToolCall(id="2", name="echo", arguments={"text": "hi"})]),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            runner = AgentRunner(
                provider=repeating,
                tools=ToolRegistry([echo]),
                system_prompt="test",
                trace_dir=tmp,
            )
            res = runner.run("loop test")
            self.assertEqual(res.stopped_reason, "loop_detected")
            self.assertTrue(Path(res.trace_path).exists())
            summary = format_trace_summary(res.trace_path)
            self.assertIn("LOOP_DETECTED", summary)

    def test_hitl_guardrail_blocks_dangerous_tool(self) -> None:
        @tool(description="Delete something.", dangerous=True)
        def wipe() -> str:
            return "wiped"

        provider = MockProvider(
            scripted_responses=[
                ModelResponse(tool_calls=[ToolCall(id="1", name="wipe", arguments={})]),
                ModelResponse(content="Understood, action cancelled."),
            ]
        )
        hook = ConfirmDangerousToolHook(approver=lambda _call, _spec: False)
        runner = AgentRunner(
            provider=provider,
            tools=ToolRegistry([wipe]),
            system_prompt="test",
            hooks=[hook],
            trace_dir=None,
        )
        res = runner.run("wipe workspace")
        self.assertEqual(res.stopped_reason, "completed")
        tool_msgs = [m for m in res.messages if m.role == "tool"]
        self.assertIn("Blocked by guardrail", tool_msgs[0].content)


class TestProviders(unittest.TestCase):
    def test_openai_compat_roundtrip(self) -> None:
        @tool(description="Ping")
        def ping(host: str) -> str:
            return host

        def fake_post(url, payload, headers, timeout_s):
            self.assertTrue(url.endswith("/chat/completions"))
            self.assertEqual(payload["model"], "deepseek-chat")
            return {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_abc",
                                    "type": "function",
                                    "function": {"name": "ping", "arguments": '{"host": "localhost"}'},
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }

        provider = OpenAICompatProvider(
            model="deepseek-chat",
            api_key="sk-test",
            base_url="https://api.deepseek.com/v1",
            http_post=fake_post,
        )
        resp = provider.generate([Message(role="user", content="ping")], [ping])
        self.assertEqual(len(resp.tool_calls), 1)
        self.assertEqual(resp.tool_calls[0].arguments["host"], "localhost")
        self.assertEqual(resp.usage.total_tokens, 15)

    def test_anthropic_roundtrip(self) -> None:
        @tool(description="Ping")
        def ping(host: str) -> str:
            return host

        def fake_post(url, payload, headers, timeout_s):
            self.assertTrue(url.endswith("/v1/messages"))
            self.assertIn("system", payload)
            return {
                "content": [
                    {"type": "text", "text": "Calling ping."},
                    {"type": "tool_use", "id": "toolu_1", "name": "ping", "input": {"host": "127.0.0.1"}},
                ],
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 12, "output_tokens": 8},
            }

        provider = AnthropicProvider(model="claude-sonnet-4-20250514", api_key="ant-test", http_post=fake_post)
        resp = provider.generate(
            [Message(role="system", content="Be brief"), Message(role="user", content="ping")],
            [ping],
        )
        self.assertEqual(resp.tool_calls[0].name, "ping")
        self.assertEqual(resp.usage.total_tokens, 20)

    def test_gemini_roundtrip(self) -> None:
        @tool(description="Ping")
        def ping(host: str) -> str:
            return host

        def fake_post(url, payload, headers, timeout_s):
            self.assertIn("generateContent", url)
            return {
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [{"functionCall": {"name": "ping", "args": {"host": "google.com"}}}]
                        },
                    }
                ],
                "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 4, "totalTokenCount": 13},
            }

        provider = GeminiProvider(model="gemini-2.5-flash", api_key="gem-test", http_post=fake_post)
        resp = provider.generate([Message(role="user", content="ping")], [ping])
        self.assertEqual(resp.tool_calls[0].arguments["host"], "google.com")
        self.assertEqual(resp.usage.total_tokens, 13)

    def test_factory_specs(self) -> None:
        self.assertIsInstance(create_provider("mock"), MockProvider)
        self.assertIsInstance(create_provider("deepseek:deepseek-chat", api_key="k"), OpenAICompatProvider)
        self.assertIsInstance(create_provider("qwen:qwen-max", api_key="k"), OpenAICompatProvider)
        self.assertIsInstance(create_provider("anthropic:claude-sonnet-4-20250514", api_key="k"), AnthropicProvider)
        self.assertIsInstance(create_provider("gemini:gemini-2.5-flash", api_key="k"), GeminiProvider)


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


class TestV02Upgrades(unittest.TestCase):
    def test_anthropic_merges_tool_results_and_prompt_caching(self) -> None:
        provider = AnthropicProvider(model="claude-sonnet-4-20250514", api_key="k", enable_prompt_caching=True)
        msgs = [
            Message(role="system", content="System rules"),
            Message(role="user", content="Check two things"),
            Message(
                role="assistant",
                tool_calls=[
                    ToolCall(id="tu_1", name="a", arguments={}),
                    ToolCall(id="tu_2", name="b", arguments={}),
                ],
            ),
            Message(role="tool", content="res_a", tool_call_id="tu_1", name="a"),
            Message(role="tool", content="res_b", tool_call_id="tu_2", name="b"),
        ]
        payload = provider.build_payload(msgs, [])
        self.assertIsInstance(payload["system"], list)
        self.assertEqual(payload["system"][0]["cache_control"], {"type": "ephemeral"})
        self.assertEqual(len(payload["messages"]), 3)  # user, assistant, merged user
        merged_user = payload["messages"][2]
        self.assertEqual(merged_user["role"], "user")
        self.assertEqual(len(merged_user["content"]), 2)
        self.assertEqual(merged_user["content"][0]["tool_use_id"], "tu_1")
        self.assertEqual(merged_user["content"][1]["tool_use_id"], "tu_2")

    def test_gemini_merges_function_responses_and_thought_signature(self) -> None:
        provider = GeminiProvider(model="gemini-2.5-flash", api_key="k")
        raw_resp = {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "parts": [
                            {
                                "functionCall": {"id": "fc_1", "name": "t1", "args": {"x": 1}},
                                "thoughtSignature": "sig_xyz",
                            },
                            {"functionCall": {"name": "t2", "args": {"y": 2}}},
                        ]
                    },
                }
            ]
        }
        parsed = provider.parse_response(raw_resp)
        self.assertEqual(parsed.tool_calls[0].id, "fc_1")
        self.assertEqual(parsed.tool_calls[0].metadata.get("thought_signature"), "sig_xyz")

        payload = provider.build_payload(
            [
                Message(role="user", content="go"),
                Message(role="assistant", tool_calls=parsed.tool_calls),
                Message(role="tool", content="out1", tool_call_id="fc_1", name="t1"),
                Message(role="tool", content="out2", tool_call_id="gemini_call_2", name="t2"),
            ],
            [],
        )
        self.assertEqual(len(payload["contents"]), 3)  # user, model, merged user
        model_parts = payload["contents"][1]["parts"]
        self.assertEqual(model_parts[0]["thoughtSignature"], "sig_xyz")
        resp_parts = payload["contents"][2]["parts"]
        self.assertEqual(len(resp_parts), 2)
        self.assertEqual(resp_parts[0]["functionResponse"]["name"], "t1")
        self.assertEqual(resp_parts[1]["functionResponse"]["name"], "t2")

    def test_context_manager_preserves_initial_user_task_and_drops_tool_turns_atomically(self) -> None:
        ctx = ContextManager("Sys", max_tokens=55)
        ctx.add(Message(role="user", content="ORIGINAL TASK"))
        ctx.add(Message(role="assistant", tool_calls=[ToolCall(id="1", name="read", arguments={"p": "a" * 80})]))
        ctx.add(Message(role="tool", content="big output " + ("y" * 120), tool_call_id="1", name="read"))
        ctx.add(Message(role="assistant", content="Middle reply " + ("z" * 120)))
        ctx.add(Message(role="user", content="Latest follow-up"))

        msgs = ctx.messages()
        self.assertEqual(msgs[0].role, "system")
        self.assertEqual(msgs[1].role, "user")
        self.assertEqual(msgs[1].content, "ORIGINAL TASK")
        self.assertEqual(msgs[-1].content, "Latest follow-up")
        # Ensure no orphaned tool message follows user directly
        for idx in range(1, len(msgs)):
            if msgs[idx].role == "tool":
                self.assertEqual(msgs[idx - 1].role, "assistant")

    def test_tool_timeout_is_non_blocking(self) -> None:
        @tool(description="Sleep too long.", timeout_s=0.1)
        def sleepy() -> str:
            time.sleep(1.5)
            return "done"

        registry = ToolRegistry([sleepy])
        t0 = time.perf_counter()
        res = registry.execute(ToolCall(id="c1", name="sleepy", arguments={}))
        elapsed = time.perf_counter() - t0
        self.assertFalse(res.ok)
        self.assertIn("timed out", res.output)
        self.assertLess(elapsed, 0.6)

    def test_tool_schema_annotated_literal_validation_and_truncation(self) -> None:
        @tool(description="Choose mode.")
        def pick(
            mode: Annotated[Literal["fast", "safe"], "Execution mode"],
            count: int,
        ) -> str:
            return f"{mode}:{count}"

        props = pick.parameters["properties"]
        self.assertEqual(props["mode"]["type"], "string")
        self.assertEqual(props["mode"]["enum"], ["fast", "safe"])
        self.assertEqual(props["mode"]["description"], "Execution mode")

        registry = ToolRegistry([pick], max_output_chars=120)
        bad_missing = registry.execute(ToolCall(id="c1", name="pick", arguments={"mode": "fast"}))
        self.assertFalse(bad_missing.ok)
        self.assertIn("missing required", bad_missing.output)

        bad_extra = registry.execute(ToolCall(id="c2", name="pick", arguments={"mode": "fast", "count": 1, "extra": 9}))
        self.assertFalse(bad_extra.ok)
        self.assertIn("unexpected argument", bad_extra.output)

        truncated = truncate_output(("A" * 100) + ("B" * 200) + ("C" * 100), 120)
        self.assertLessEqual(len(truncated), 120)
        self.assertIn("truncated", truncated)
        self.assertTrue(truncated.startswith("AAAA"))
        self.assertTrue(truncated.endswith("CCCC"))

    def test_runner_retries_only_retryable_http_errors(self) -> None:
        class Flaky429Provider(MockProvider):
            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            def generate(self, messages, tools):
                self.calls += 1
                if self.calls == 1:
                    raise ProviderHTTPError(429, "https://api.example.com", "rate limit", retry_after=0.01)
                return ModelResponse(content="Recovered after 429")

        p_retry = Flaky429Provider()
        runner_ok = AgentRunner(provider=p_retry, tools=ToolRegistry(), system_prompt="s", max_retries=2, trace_dir=None)
        res_ok = runner_ok.run("hi")
        self.assertEqual(res_ok.stopped_reason, "completed")
        self.assertEqual(p_retry.calls, 2)

        class Auth401Provider(MockProvider):
            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            def generate(self, messages, tools):
                self.calls += 1
                raise ProviderHTTPError(401, "https://api.example.com", "invalid api key")

        p_auth = Auth401Provider()
        runner_fail = AgentRunner(provider=p_auth, tools=ToolRegistry(), system_prompt="s", max_retries=2, trace_dir=None)
        res_fail = runner_fail.run("hi")
        self.assertEqual(res_fail.stopped_reason, "error")
        self.assertEqual(p_auth.calls, 1)

    def test_parallel_read_only_tools_preserve_order_and_concurrency(self) -> None:
        import threading

        barrier = threading.Barrier(2, timeout=1.0)

        @tool(description="Concurrent read tool.")
        def slow_read(tag: str) -> str:
            # Both calls must enter simultaneously; sequential execution would time out
            barrier.wait()
            return f"val:{tag}"

        provider = MockProvider(
            scripted_responses=[
                ModelResponse(
                    tool_calls=[
                        ToolCall(id="1", name="slow_read", arguments={"tag": "first"}),
                        ToolCall(id="2", name="slow_read", arguments={"tag": "second"}),
                    ]
                ),
                ModelResponse(content="Done"),
            ]
        )
        runner = AgentRunner(provider=provider, tools=ToolRegistry([slow_read]), system_prompt="s", trace_dir=None)
        res = runner.run("parallel")
        self.assertEqual(res.stopped_reason, "completed")
        tool_msgs = [m for m in res.messages if m.role == "tool"]
        self.assertEqual([m.content for m in tool_msgs], ["val:first", "val:second"])

    def test_session_persistence_events_budget_and_oscillation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sess_path = Path(tmp) / "chat.session.jsonl"
            session = Session(branch="general", path=sess_path)
            events: list[Event] = []

            p1 = MockProvider(scripted_responses=[ModelResponse(content="Reply 1", usage=Usage(total_tokens=20))])
            runner1 = AgentRunner(provider=p1, tools=ToolRegistry(), system_prompt="sys", trace_dir=None)
            runner1.run("Turn 1", session=session, on_event=events.append)
            self.assertTrue(sess_path.exists())
            self.assertEqual(events[0].type, "run_start")
            self.assertEqual(events[-1].type, "run_end")

            loaded = Session.load(sess_path)
            self.assertEqual(len(loaded.history()), 2)
            p2 = MockProvider(scripted_responses=[ModelResponse(content="Reply 2", usage=Usage(total_tokens=20))])
            runner2 = AgentRunner(provider=p2, tools=ToolRegistry(), system_prompt="sys", trace_dir=None)
            res2 = runner2.run("Turn 2", session=loaded)
            user_turns = [m.content for m in res2.messages if m.role == "user"]
            self.assertEqual(user_turns, ["Turn 1", "Turn 2"])

        # Token budget stop
        p_budget = MockProvider(
            scripted_responses=[
                ModelResponse(
                    tool_calls=[ToolCall(id="1", name="noop", arguments={})],
                    usage=Usage(total_tokens=150),
                )
            ]
        )
        runner_budget = AgentRunner(
            provider=p_budget,
            tools=ToolRegistry([tool(description="noop")(lambda: "ok")]),
            system_prompt="sys",
            max_total_tokens=100,
            trace_dir=None,
        )
        res_budget = runner_budget.run("budget")
        self.assertEqual(res_budget.stopped_reason, "budget_exceeded")

        # Oscillation detection (A -> B -> A -> B)
        @tool(description="A")
        def ta() -> str:
            return "a"

        @tool(description="B")
        def tb() -> str:
            return "b"

        p_osc = MockProvider(
            scripted_responses=[
                ModelResponse(tool_calls=[ToolCall(id="1", name="ta", arguments={})]),
                ModelResponse(tool_calls=[ToolCall(id="2", name="tb", arguments={})]),
                ModelResponse(tool_calls=[ToolCall(id="3", name="ta", arguments={})]),
                ModelResponse(tool_calls=[ToolCall(id="4", name="tb", arguments={})]),
            ]
        )
        runner_osc = AgentRunner(provider=p_osc, tools=ToolRegistry([ta, tb]), system_prompt="sys", trace_dir=None)
        res_osc = runner_osc.run("oscillate")
        self.assertEqual(res_osc.stopped_reason, "loop_detected")
        self.assertEqual(res_osc.steps, 4)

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

    def test_load_dotenv_respects_quotes_comments_and_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                '# comment\nexport TEST_MINI_A="hello world"\nTEST_MINI_B=\'single\'\nEMPTY=\n',
                encoding="utf-8",
            )
            old_a = os.environ.pop("TEST_MINI_A", None)
            old_b = os.environ.get("TEST_MINI_B")
            os.environ["TEST_MINI_B"] = "keep_me"
            try:
                loaded = load_dotenv(env_file, override=False)
                self.assertEqual(loaded["TEST_MINI_A"], "hello world")
                self.assertEqual(os.environ["TEST_MINI_A"], "hello world")
                self.assertEqual(os.environ["TEST_MINI_B"], "keep_me")
                load_dotenv(env_file, override=True)
                self.assertEqual(os.environ["TEST_MINI_B"], "single")
            finally:
                os.environ.pop("TEST_MINI_A", None)
                if old_a is not None:
                    os.environ["TEST_MINI_A"] = old_a
                if old_b is not None:
                    os.environ["TEST_MINI_B"] = old_b
                else:
                    os.environ.pop("TEST_MINI_B", None)


class TestV03EnterpriseCore(unittest.TestCase):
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

            # 1. Viewer role is denied immediately by PolicyRule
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

            # 2. Operator role refunding >= 100 pauses with waiting_approval, then resumes after approval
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

            # Reload persisted session from FileSessionStore and approve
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

    def test_provider_router_fallback_circuit_breaker_and_cost_budget(self) -> None:
        class Failing503Provider(MockProvider):
            def __init__(self) -> None:
                super().__init__()
                self.name = "openai_compat:gpt-4o"
                self.calls = 0

            def generate(self, messages, tools):
                self.calls += 1
                raise ProviderHTTPError(503, "https://primary.example", "service unavailable")

        class BackupProvider(MockProvider):
            def __init__(self) -> None:
                super().__init__(
                    scripted_responses=[
                        ModelResponse(
                            content="Backup answer",
                            usage=Usage(prompt_tokens=1_000_000, completion_tokens=0, total_tokens=1_000_000),
                        )
                    ]
                )
                self.name = "gemini:gemini-2.5-flash"

        primary = Failing503Provider()
        backup = BackupProvider()
        router = ProviderRouter([primary, backup], failure_threshold=2, cooldown_s=60.0)

        # Two failures open the circuit on primary
        resp1 = router.generate([Message(role="user", content="1")], [])
        self.assertEqual(resp1.content, "Backup answer")
        resp2 = router.generate([Message(role="user", content="2")], [])
        self.assertEqual(resp2.content, "Backup answer")
        self.assertTrue(router.circuit_open(0))
        self.assertEqual(primary.calls, 2)

        # Third call skips open primary completely
        router.generate([Message(role="user", content="3")], [])
        self.assertEqual(primary.calls, 2)
        self.assertEqual(router.last_used_provider, "gemini:gemini-2.5-flash")

        # CostLedger calculation & max_cost_usd budget stop
        ledger = CostLedger({"gemini-2.5-flash": ModelPricing(0.15, 0.60)})
        runner = AgentRunner(
            provider=router,
            tools=ToolRegistry([tool(description="noop")(lambda: "ok")]),
            system_prompt="sys",
            max_cost_usd=0.05,
            cost_ledger=ledger,
            trace_dir=None,
        )
        res = runner.run("cost check")
        self.assertEqual(res.stopped_reason, "budget_exceeded")
        self.assertAlmostEqual(res.cost_usd, 0.15, places=6)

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
        runner = AgentRunner(
            provider=provider,
            tools=ToolRegistry(),
            system_prompt="sys",
            response_schema=schema,
            max_steps=4,
            trace_dir=None,
        )
        events = list(runner.run_stream("grade this"))
        types = [e.type for e in events]
        self.assertIn("schema_retry", types)
        self.assertEqual(events[-1].type, "run_end")
        result = events[-1].data["result"]
        self.assertEqual(result.stopped_reason, "completed")
        self.assertEqual(result.parsed_output, {"status": "pass", "score": 95})

        # CancelToken mid-run cancellation + MemorySessionStore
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
        runner_cancel = AgentRunner(
            provider=p_cancel,
            tools=ToolRegistry([trigger_cancel]),
            system_prompt="sys",
            session_store=store,
            trace_dir=None,
        )
        res_cancel = runner_cancel.run("go", session=sess, cancel_token=token)
        self.assertEqual(res_cancel.stopped_reason, "cancelled")
        self.assertIn("user aborted", res_cancel.final_output)
        self.assertIsNotNone(store.load("cancel-sess"))


class TestV04EnterpriseExtensions(unittest.TestCase):
    def test_subagent_context_propagation_allowed_branches_and_max_depth(self) -> None:
        child_provider = MockProvider()
        sink = MemoryTraceSink()
        sub_tool = create_subagent_tool(
            child_provider,
            config=SubagentConfig(max_depth=2, default_max_steps=4, allowed_branches=("general", "research")),
            trace_sink=sink,
        )

        # Parent delegates to 'general' branch
        parent_provider = MockProvider(
            scripted_responses=[
                ModelResponse(
                    tool_calls=[
                        ToolCall(
                            id="1",
                            name="spawn_subagent",
                            arguments={"task": "Compute 24*7", "branch": "general"},
                        )
                    ]
                ),
                ModelResponse(content="Parent integrated subagent output."),
            ]
        )
        ctx = RunContext(tenant_id="ent-01", user_id="mgr-1", trace_id="trace-shared-1", roles=("admin",))
        runner = AgentRunner(
            provider=parent_provider,
            tools=ToolRegistry([sub_tool]),
            system_prompt="parent",
            trace_sink=sink,
        )
        res = runner.run("delegate", context=ctx)
        self.assertEqual(res.stopped_reason, "completed")
        tool_out = json.loads(next(m for m in res.messages if m.role == "tool").content)
        self.assertEqual(tool_out["branch"], "general")
        self.assertEqual(tool_out["depth"], 1)
        self.assertEqual(tool_out["stopped_reason"], "completed")

        # Verify trace_id and tenant_id propagated into child run_start event
        child_events = [
            ev
            for run_events in sink._events.values()
            for ev in run_events
            if ev["event"] == "run_start" and ev["payload"].get("branch") == "general:sub"
        ]
        self.assertEqual(len(child_events), 1)
        self.assertEqual(child_events[0]["payload"]["tenant_id"], "ent-01")
        self.assertEqual(child_events[0]["payload"]["trace_id"], "trace-shared-1")

        # Disallowed branch blocked
        reg = ToolRegistry([sub_tool])
        disallowed = reg.execute(
            ToolCall(id="2", name="spawn_subagent", arguments={"task": "code", "branch": "coding"}),
            context=ctx,
        )
        self.assertFalse(disallowed.ok)
        self.assertIn("not in allowed_branches", disallowed.output)

        # Max depth reached blocked
        too_deep_ctx = RunContext(tenant_id="ent-01", metadata={"_subagent_depth": 2})
        depth_err = reg.execute(
            ToolCall(id="3", name="spawn_subagent", arguments={"task": "loop", "branch": "general"}),
            context=too_deep_ctx,
        )
        self.assertFalse(depth_err.ok)
        self.assertIn("max depth", depth_err.output)

    def test_skill_registry_discovery_index_and_runner_loading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            skill_dir = Path(tmp) / "incident-triage"
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(
                "---\nname: incident-triage\ndescription: Triage production P1 incidents.\n---\n"
                "# SOP\n1. Check error budget\n2. Rollback bad deploy\n",
                encoding="utf-8",
            )

            registry = SkillRegistry()
            found = registry.discover([tmp])
            self.assertEqual(len(found), 1)
            index_text = registry.prompt_index()
            self.assertIn("<available_skills>", index_text)
            self.assertIn("incident-triage: Triage production P1 incidents.", index_text)

            provider = MockProvider(
                scripted_responses=[
                    ModelResponse(tool_calls=[ToolCall(id="1", name="load_skill", arguments={"name": "incident-triage"})]),
                    ModelResponse(content="Followed SOP."),
                ]
            )
            runner = AgentRunner(
                provider=provider,
                tools=ToolRegistry([registry.build_tool()]),
                system_prompt=f"Base\n{index_text}",
                trace_dir=None,
            )
            res = runner.run("Help triage P1")
            self.assertEqual(res.stopped_reason, "completed")
            tool_msg = next(m for m in res.messages if m.role == "tool")
            self.assertIn("Rollback bad deploy", tool_msg.content)

    def test_stdio_mcp_client_end_to_end_with_runner(self) -> None:
        mock_server = """
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    req_id = req.get("id")
    method = req.get("method")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2024-11-05", "serverInfo": {"name": "mock-mcp"}}}
    elif method == "tools/list":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": "echo_upper",
                        "description": "Uppercase text via MCP.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"text": {"type": "string"}},
                            "required": ["text"],
                        },
                    },
                    {
                        "name": "fail_tool",
                        "description": "Always returns isError.",
                        "inputSchema": {"type": "object", "properties": {}, "required": []},
                    },
                ]
            },
        }
    elif method == "tools/call":
        params = req.get("params") or {}
        if params.get("name") == "echo_upper":
            val = str((params.get("arguments") or {}).get("text", "")).upper()
            resp = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": val}], "isError": False}}
        else:
            resp = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": "boom"}], "isError": True}}
    else:
        continue
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
"""
        with StdioMCPClient([sys.executable, "-c", mock_server], timeout_s=5.0) as client:
            self.assertEqual(client.server_info["serverInfo"]["name"], "mock-mcp")
            specs = client.to_tool_specs(prefix="mcp_")
            self.assertEqual([s.name for s in specs], ["mcp_echo_upper", "mcp_fail_tool"])

            reg = ToolRegistry(specs)
            provider = MockProvider(
                scripted_responses=[
                    ModelResponse(tool_calls=[ToolCall(id="1", name="mcp_echo_upper", arguments={"text": "hello mcp"})]),
                    ModelResponse(content="MCP said HELLO MCP"),
                ]
            )
            runner = AgentRunner(provider=provider, tools=reg, system_prompt="sys", trace_dir=None)
            res = runner.run("call mcp")
            self.assertEqual(res.stopped_reason, "completed")
            self.assertEqual(next(m for m in res.messages if m.role == "tool").content, "HELLO MCP")

            err_res = reg.execute(ToolCall(id="2", name="mcp_fail_tool", arguments={}))
            self.assertFalse(err_res.ok)
            self.assertIn("boom", err_res.output)

    def test_eval_suite_reports_and_regression_gate(self) -> None:
        suite = EvalSuite(
            "enterprise-gate",
            [
                SuiteCase(
                    name="case_ok",
                    prompt="p1",
                    expected_substrings=["alpha"],
                    max_steps=3,
                    max_cost_usd=0.10,
                    checks=[lambda r: ("alpha" in r.final_output, "must contain alpha")],
                ),
                SuiteCase(
                    name="case_beta",
                    prompt="p2",
                    expected_substrings=["beta"],
                    max_steps=3,
                ),
            ],
        )

        p_base = MockProvider(
            scripted_responses=[
                ModelResponse(content="alpha ok", usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150)),
                ModelResponse(content="beta ok", usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150)),
            ]
        )
        r_base = AgentRunner(provider=p_base, tools=ToolRegistry(), system_prompt="s", trace_dir=None)
        base_report = suite.run(r_base.run, version="v0.3.0")
        self.assertEqual(base_report.pass_rate, 1.0)
        self.assertIn("## EvalReport: enterprise-gate", base_report.to_markdown())

        with tempfile.TemporaryDirectory() as tmp:
            rpt_path = base_report.save(Path(tmp) / "baseline.json")
            loaded_report = EvalReport.load(rpt_path)
            self.assertEqual(loaded_report.passed_count, 2)

        # Candidate regresses on case_beta
        p_cand = MockProvider(
            scripted_responses=[
                ModelResponse(content="alpha ok", usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150)),
                ModelResponse(content="wrong output", usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150)),
            ]
        )
        r_cand = AgentRunner(provider=p_cand, tools=ToolRegistry(), system_prompt="s", trace_dir=None)
        cand_report = suite.run(r_cand.run, version="v0.4.0")
        self.assertEqual(cand_report.pass_rate, 0.5)

        diff_blocked = compare_reports(base_report, cand_report, min_pass_rate=0.9)
        self.assertFalse(diff_blocked.gate_passed)
        self.assertEqual(diff_blocked.newly_failed, ["case_beta"])
        self.assertIn("BLOCKED", diff_blocked.to_markdown())

        diff_ok = compare_reports(base_report, base_report, min_pass_rate=1.0)
        self.assertTrue(diff_ok.gate_passed)


class TestV05ProductionDeliveryAndStreaming(unittest.TestCase):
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
            # Include path traversal characters in tenant_id to verify sanitization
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
            self.assertEqual(len(csv_lines), 3)  # header + 2 rows
            self.assertTrue(csv_lines[0].startswith("run_id,branch,tenant_id"))

    def test_webhook_hmac_retry_im_bots_and_delivery_pipeline_routing(self) -> None:
        calls: list[tuple[str, dict, dict]] = []

        def flaky_post(url, payload, headers, timeout_s):
            calls.append((url, payload, headers))
            if url.endswith("/flaky") and len([c for c in calls if c[0].endswith("/flaky")]) == 1:
                raise ProviderHTTPError(503, url, "busy")
            return {"ok": True}

        webhook = WebhookOutputSink(
            "https://hooks.example.com/flaky",
            secret="my-secret",
            http_post=flaky_post,
            max_retries=2,
        )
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

        # Verify HMAC-SHA256 signature & Idempotency-Key
        wh_url, wh_payload, wh_headers = next(c for c in calls if c[0].endswith("/flaky"))
        self.assertEqual(wh_headers["X-Idempotency-Key"], res.run_id)
        canonical = json.dumps(wh_payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
        expected_sig = "sha256=" + hmac.new(b"my-secret", canonical, hashlib.sha256).hexdigest()
        self.assertEqual(wh_headers["X-Signature-256"], expected_sig)

        # Verify IM payload formats
        feishu_payload = next(p for u, p, _h in calls if "feishu" in u)
        self.assertEqual(feishu_payload["msg_type"], "interactive")
        wecom_payload = next(p for u, p, _h in calls if "weixin" in u)
        self.assertEqual(wecom_payload["msg_type"], "markdown")
        ding_payload = next(p for u, p, _h in calls if "dingtalk" in u)
        self.assertEqual(ding_payload["msgtype"], "markdown")

    def test_dry_run_and_tool_call_idempotency_dedupe(self) -> None:
        side_effects: list[str] = []

        @tool(description="Read value.")
        def read_val(k: str) -> str:
            side_effects.append(f"read:{k}")
            return f"v={k}"

        @tool(description="Mutate value.", dangerous=True)
        def write_val(k: str) -> str:
            side_effects.append(f"write:{k}")
            return "written"

        reg = ToolRegistry([read_val, write_val])
        p_dry = MockProvider(
            scripted_responses=[
                ModelResponse(
                    tool_calls=[
                        ToolCall(id="c1", name="read_val", arguments={"k": "a"}),
                        ToolCall(id="c2", name="write_val", arguments={"k": "a"}),
                    ]
                ),
                ModelResponse(content="Dry run finished"),
            ]
        )
        runner = AgentRunner(provider=p_dry, tools=reg, system_prompt="sys", dry_run=True, trace_dir=None)
        res_dry = runner.run("test dry run")
        self.assertEqual(res_dry.stopped_reason, "completed")
        self.assertEqual(side_effects, ["read:a"])  # dangerous write was NOT executed
        tool_outputs = [m.content for m in res_dry.messages if m.role == "tool"]
        self.assertIn("[DRY RUN]", tool_outputs[1])

        # Idempotency dedupe when same call_id appears again in resumed session
        side_effects.clear()
        sess = Session(messages=[
            Message(role="user", content="prev"),
            Message(role="tool", content="cached_v", tool_call_id="dup_1", name="read_val"),
        ])
        p_dedupe = MockProvider(
            scripted_responses=[
                ModelResponse(tool_calls=[ToolCall(id="dup_1", name="read_val", arguments={"k": "x"})]),
                ModelResponse(content="Used cached"),
            ]
        )
        runner2 = AgentRunner(provider=p_dedupe, tools=reg, system_prompt="sys", trace_dir=None)
        res_dedupe = runner2.run("again", session=sess)
        self.assertEqual(res_dedupe.stopped_reason, "completed")
        self.assertEqual(side_effects, [])
        self.assertEqual(res_dedupe.messages[-2].content, "cached_v")

    def test_context_compaction_and_artifact_offloading(self) -> None:
        # 1. ContextManager compaction (deterministic & LLM compactor)
        ctx = ContextManager("Sys", max_tokens=70, compactor=summarize_messages)
        ctx.add(Message(role="user", content="MAIN GOAL"))
        ctx.add(Message(role="assistant", content="Step 1 note " + ("a" * 160)))
        ctx.add(Message(role="user", content="Followup 1 " + ("b" * 160)))
        ctx.add(Message(role="user", content="Latest step"))
        msgs = ctx.messages()
        self.assertEqual(msgs[1].content, "MAIN GOAL")
        self.assertTrue(any("[Compacted History]" in m.content for m in msgs))

        llm_compactor = make_llm_compactor(MockProvider(scripted_responses=[ModelResponse(content="LLM compact summary")]))
        ctx_llm = ContextManager("Sys", max_tokens=70, compactor=llm_compactor)
        ctx_llm.add(Message(role="user", content="MAIN GOAL"))
        ctx_llm.add(Message(role="assistant", content="Long turn " + ("x" * 240)))
        ctx_llm.add(Message(role="user", content="Latest"))
        self.assertTrue(any("LLM compact summary" in m.content for m in ctx_llm.messages()))

        # 2. ArtifactStore offloading & read_artifact tool
        with tempfile.TemporaryDirectory() as tmp:
            store = FileArtifactStore(tmp)
            mem_store = MemoryArtifactStore()
            self.assertIsNone(mem_store.get("missing"))

            @tool(description="Dump huge text.")
            def dump_big() -> str:
                return "HEAD-" + ("M" * 400) + "-TAIL"

            read_art = create_artifact_read_tool(store)
            reg = ToolRegistry([dump_big, read_art], max_output_chars=120, artifact_store=store)
            out = reg.execute(ToolCall(id="1", name="dump_big", arguments={}), context=RunContext(tenant_id="t9"))
            self.assertTrue(out.ok)
            self.assertIn("[full output stored as artifact:", out.output)
            art_id = out.output.split("artifact: ")[1].rstrip("]")
            slice_res = reg.execute(ToolCall(id="2", name="read_artifact", arguments={"artifact_id": art_id, "offset": 0, "max_chars": 10}))
            self.assertTrue(slice_res.ok)
            self.assertEqual(slice_res.output, "HEAD-MMMMM")

    def test_sse_token_streaming_and_asyncio_runner(self) -> None:
        # 1. OpenAICompatProvider.generate_stream (text + chunked tool_calls)
        def fake_openai_sse(url, payload, headers, timeout_s):
            self.assertTrue(payload["stream"])
            yield None, json.dumps({"choices": [{"delta": {"content": "Hel"}}]})
            yield None, json.dumps({"choices": [{"delta": {"content": "lo"}}]})
            yield None, json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "pi", "arguments": '{"a":'}}]}}]})
            yield None, json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "ng", "arguments": " 1}"}}]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}})
            yield None, "[DONE]"

        oai = OpenAICompatProvider(model="gpt-4o-mini", api_key="k", http_stream=fake_openai_sse)
        oai_chunks = list(oai.generate_stream([Message(role="user", content="hi")], []))
        self.assertEqual([c for c in oai_chunks if isinstance(c, str)], ["Hel", "lo"])
        oai_resp = oai_chunks[-1]
        self.assertIsInstance(oai_resp, ModelResponse)
        self.assertEqual(oai_resp.content, "Hello")
        self.assertEqual(oai_resp.tool_calls[0].name, "ping")
        self.assertEqual(oai_resp.tool_calls[0].arguments, {"a": 1})

        # 2. AnthropicProvider.generate_stream
        def fake_ant_sse(url, payload, headers, timeout_s):
            self.assertTrue(payload["stream"])
            yield "message_start", json.dumps({"type": "message_start", "message": {"usage": {"input_tokens": 11}}})
            yield "content_block_delta", json.dumps({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi "}})
            yield "content_block_start", json.dumps({"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "tu_9", "name": "ping"}})
            yield "content_block_delta", json.dumps({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"x": 2}'}})
            yield "message_delta", json.dumps({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 6}})

        ant = AnthropicProvider(model="claude-sonnet-4-20250514", api_key="k", http_stream=fake_ant_sse)
        ant_chunks = list(ant.generate_stream([Message(role="user", content="hi")], []))
        self.assertEqual([c for c in ant_chunks if isinstance(c, str)], ["Hi "])
        ant_resp = ant_chunks[-1]
        self.assertEqual(ant_resp.tool_calls[0].id, "tu_9")
        self.assertEqual(ant_resp.tool_calls[0].arguments, {"x": 2})
        self.assertEqual(ant_resp.usage.total_tokens, 17)

        # 3. AgentRunner.arun & arun_stream with stream_tokens=True
        async def _run_async() -> None:
            runner = AgentRunner(
                provider=MockProvider(scripted_responses=[ModelResponse(content="Streaming async hello world!")]),
                tools=ToolRegistry(),
                system_prompt="sys",
                stream_tokens=True,
                trace_dir=None,
            )
            streamed_events = [ev async for ev in runner.arun_stream("hi")]
            deltas = [e.data["delta"] for e in streamed_events if e.type == "text_delta"]
            self.assertEqual("".join(deltas), "Streaming async hello world!")
            self.assertEqual(streamed_events[-1].type, "run_end")

            runner2 = AgentRunner(
                provider=MockProvider(scripted_responses=[ModelResponse(content="Async result")]),
                tools=ToolRegistry(),
                system_prompt="sys",
                trace_dir=None,
            )
            res = await runner2.arun("hi")
            self.assertEqual(res.final_output, "Async result")

        asyncio.run(_run_async())


class TestV06EnterpriseProduction(unittest.TestCase):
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

        p_a = ThreadSafeActionProvider("mock:a")
        router = ProviderRouter([p_a])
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

                # Receiver recovers -> replay DLQ succeeds and clears stored entry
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

    def test_gemini_header_auth_sse_stream_and_router_stream_failover(self) -> None:
        observed_urls: list[str] = []
        observed_headers: list[dict[str, str]] = []

        def fake_gemini_sse(url, payload, headers, timeout_s):
            observed_urls.append(url)
            observed_headers.append(headers)
            yield None, json.dumps({"candidates": [{"content": {"parts": [{"text": "Gem "}]}}]})
            yield None, json.dumps({
                "candidates": [{
                    "finishReason": "STOP",
                    "content": {"parts": [{"functionCall": {"name": "ping", "args": {"h": "1"}}, "thoughtSignature": "ts_1"}]},
                }],
                "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2, "totalTokenCount": 6},
            })

        gem = GeminiProvider(model="gemini-2.5-flash", api_key="gem-secret-key", http_stream=fake_gemini_sse)
        chunks = list(gem.generate_stream([Message(role="user", content="hi")], []))
        self.assertEqual([c for c in chunks if isinstance(c, str)], ["Gem "])
        resp = chunks[-1]
        self.assertEqual(resp.tool_calls[0].metadata["thought_signature"], "ts_1")
        self.assertNotIn("gem-secret-key", observed_urls[0])
        self.assertEqual(observed_headers[0]["x-goog-api-key"], "gem-secret-key")

        # Also verify non-streaming Gemini generate() puts key in header, not URL
        def fake_post(url, payload, headers, timeout_s):
            self.assertNotIn("gem-secret-key", url)
            self.assertEqual(headers["x-goog-api-key"], "gem-secret-key")
            return {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}

        gem_sync = GeminiProvider(model="gemini-2.5-flash", api_key="gem-secret-key", http_post=fake_post)
        self.assertEqual(gem_sync.generate([Message(role="user", content="hi")], []).content, "ok")

        # Router generate_stream failover before first delta
        class StreamFailProvider(MockProvider):
            def __init__(self) -> None:
                super().__init__()
                self.name = "primary:fail"

            def generate_stream(self, messages, tools):
                raise ProviderHTTPError(503, "https://p1", "down")
                yield ""  # pragma: no cover

        router = ProviderRouter([StreamFailProvider(), MockProvider(scripted_responses=[ModelResponse(content="Fallback streamed")])])
        routed_chunks = list(router.generate_stream([Message(role="user", content="hi")], []))
        self.assertEqual("".join(c for c in routed_chunks if isinstance(c, str)), "Fallback streamed")
        self.assertEqual(router.last_used_provider, "mock:demo")

    def test_quota_manager_rpm_and_daily_cost(self) -> None:
        qm = QuotaManager(default_rule=QuotaRule(max_requests_per_minute=2, max_daily_cost_usd=0.10))
        ledger = CostLedger({"gemini-2.5-flash": ModelPricing(0.15, 0.60)})

        class CostlyMock(MockProvider):
            def __init__(self) -> None:
                super().__init__(scripted_responses=[ModelResponse(content="ok", usage=Usage(prompt_tokens=1_000_000, completion_tokens=0, total_tokens=1_000_000))])
                self.name = "gemini:gemini-2.5-flash"

        runner = AgentRunner(provider=CostlyMock(), tools=ToolRegistry(), system_prompt="sys", quota_manager=qm, cost_ledger=ledger, trace_dir=None)
        ctx = RunContext(tenant_id="acme")
        r1 = runner.run("req 1", context=ctx)
        self.assertEqual(r1.stopped_reason, "completed")
        # r1 cost was $0.15 >= $0.10 daily limit -> r2 blocked by daily cost quota
        r2 = runner.run("req 2", context=ctx)
        self.assertEqual(r2.stopped_reason, "quota_exceeded")
        self.assertIn("Daily cost quota exceeded", r2.final_output)

        # RPM check on a second tenant
        qm2 = QuotaManager(default_rule=QuotaRule(max_requests_per_minute=1))
        runner2 = AgentRunner(provider=MockProvider(scripted_responses=[ModelResponse(content="ok")]), tools=ToolRegistry(), system_prompt="sys", quota_manager=qm2, trace_dir=None)
        self.assertEqual(runner2.run("1", context=RunContext(tenant_id="beta")).stopped_reason, "completed")
        rpm_blocked = runner2.run("2", context=RunContext(tenant_id="beta"))
        self.assertEqual(rpm_blocked.stopped_reason, "quota_exceeded")
        self.assertIn("Rate limit exceeded", rpm_blocked.final_output)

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
            # 1. /healthz open without auth
            with urllib_request.urlopen(f"{base}/healthz", timeout=5) as resp:
                self.assertEqual(json.loads(resp.read().decode("utf-8"))["status"], "ok")

            # 2. /v1/runs without auth -> 401
            unauth_req = urllib_request.Request(f"{base}/v1/runs", data=b'{"prompt":"hi"}', headers={"Content-Type": "application/json"}, method="POST")
            with self.assertRaises(urllib_error.HTTPError) as ctx_err:
                urllib_request.urlopen(unauth_req, timeout=5)
            self.assertEqual(ctx_err.exception.code, 401)

            # 3. /v1/runs with auth pauses on waiting_approval, then /resume completes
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

            # 4. /v1/runs/stream SSE endpoint
            runner.provider = MockProvider(scripted_responses=[ModelResponse(content="Streamed over HTTP")])
            sse_req = urllib_request.Request(
                f"{base}/v1/runs/stream",
                data=b'{"prompt": "stream me"}',
                headers=auth_headers,
                method="POST",
            )
            with urllib_request.urlopen(sse_req, timeout=5) as resp:
                sse_body = resp.read().decode("utf-8")
            self.assertIn("event: text_delta", sse_body)
            self.assertIn("event: run_end", sse_body)
            self.assertIn("Streamed over HTTP", sse_body)
        finally:
            server.stop()

    def test_multimodal_attachments_and_declarative_json_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "shot.png"
            img_path.write_bytes(b"\x89PNG\r\n\x1a\n")
            att_file = Attachment.from_file(img_path)
            self.assertEqual(att_file.media_type, "image/png")
            att_url = Attachment(media_type="image/jpeg", url="https://example.com/a.jpg")
            msg = Message(role="user", content="Describe", attachments=[att_file, att_url])

            # Roundtrip Message serialization with attachments
            restored = Message.from_dict(msg.to_dict())
            self.assertEqual(len(restored.attachments), 2)

            oai_payload = OpenAICompatProvider(model="gpt-4o", api_key="k").build_payload([msg], [])
            self.assertIsInstance(oai_payload["messages"][0]["content"], list)
            self.assertEqual(oai_payload["messages"][0]["content"][1]["type"], "image_url")

            ant_payload = AnthropicProvider(api_key="k").build_payload([msg], [])
            self.assertEqual(ant_payload["messages"][0]["content"][1]["type"], "image")
            self.assertEqual(ant_payload["messages"][0]["content"][1]["source"]["type"], "base64")

            gem_payload = GeminiProvider(api_key="k").build_payload([msg], [])
            self.assertIn("inlineData", gem_payload["contents"][0]["parts"][1])
            self.assertIn("fileData", gem_payload["contents"][0]["parts"][2])

            # Declarative JSON config loader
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


if __name__ == "__main__":
    unittest.main()
