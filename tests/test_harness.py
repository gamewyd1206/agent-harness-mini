"""End-to-end and unit tests for agent-harness-mini."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from agent_harness import (
    AgentRunner,
    AnthropicProvider,
    ConfirmDangerousToolHook,
    ContextManager,
    EvalCase,
    GeminiProvider,
    Message,
    MockProvider,
    ModelResponse,
    OpenAICompatProvider,
    ToolCall,
    ToolRegistry,
    Usage,
    create_provider,
    evaluate_case,
    format_trace_summary,
    get_branch,
    list_branches,
    tool,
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


if __name__ == "__main__":
    unittest.main()
