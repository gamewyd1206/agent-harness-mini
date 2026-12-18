"""Provider adapters, SSE streaming, router failover, cost ledger, dotenv, and multimodal tests."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from agent_harness.providers.base import _parse_retry_after, post_sse

from agent_harness import (
    AgentRunner,
    AnthropicProvider,
    Attachment,
    CostLedger,
    GeminiProvider,
    Message,
    MockProvider,
    ModelPricing,
    ModelResponse,
    OpenAICompatProvider,
    ProviderHTTPError,
    ProviderRouter,
    ToolCall,
    ToolRegistry,
    Usage,
    create_provider,
    load_dotenv,
    tool,
)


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
            self.assertEqual(headers["x-goog-api-key"], "gem-test")
            return {
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {"parts": [{"functionCall": {"name": "ping", "args": {"host": "google.com"}}}]},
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
        self.assertEqual(len(payload["messages"]), 3)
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
                            {"functionCall": {"id": "fc_1", "name": "t1", "args": {"x": 1}}, "thoughtSignature": "sig_xyz"},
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
        self.assertEqual(len(payload["contents"]), 3)
        self.assertEqual(payload["contents"][1]["parts"][0]["thoughtSignature"], "sig_xyz")
        resp_parts = payload["contents"][2]["parts"]
        self.assertEqual(len(resp_parts), 2)
        self.assertEqual(resp_parts[0]["functionResponse"]["name"], "t1")
        self.assertEqual(resp_parts[1]["functionResponse"]["name"], "t2")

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

        resp1 = router.generate([Message(role="user", content="1")], [])
        self.assertEqual(resp1.content, "Backup answer")
        resp2 = router.generate([Message(role="user", content="2")], [])
        self.assertEqual(resp2.content, "Backup answer")
        self.assertTrue(router.circuit_open(0))
        self.assertEqual(primary.calls, 2)

        router.generate([Message(role="user", content="3")], [])
        self.assertEqual(primary.calls, 2)
        self.assertEqual(router.last_used_provider, "gemini:gemini-2.5-flash")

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

    def test_sse_token_streaming_and_asyncio_runner(self) -> None:
        observed_payloads: list[dict] = []

        def fake_openai_sse(url, payload, headers, timeout_s):
            observed_payloads.append(payload)
            self.assertTrue(payload["stream"])
            yield None, json.dumps({"choices": [{"delta": {"content": "Hel"}}]})
            yield None, json.dumps({"choices": [{"delta": {"content": "lo"}}]})
            yield None, json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "pi", "arguments": '{"a":'}}]}}]})
            yield None, json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "ng", "arguments": " 1}"}}]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}})
            yield None, "[DONE]"

        oai = OpenAICompatProvider(model="gpt-4o-mini", api_key="k", http_stream=fake_openai_sse)
        oai_chunks = list(oai.generate_stream([Message(role="user", content="hi")], []))
        self.assertEqual(observed_payloads[0].get("stream_options"), {"include_usage": True})

        oai_no_usage = OpenAICompatProvider(model="gpt-4o-mini", api_key="k", include_stream_usage=False, http_stream=fake_openai_sse)
        list(oai_no_usage.generate_stream([Message(role="user", content="hi")], []))
        self.assertNotIn("stream_options", observed_payloads[1])
        self.assertEqual([c for c in oai_chunks if isinstance(c, str)], ["Hel", "lo"])
        oai_resp = oai_chunks[-1]
        self.assertEqual(oai_resp.content, "Hello")
        self.assertEqual(oai_resp.tool_calls[0].name, "ping")
        self.assertEqual(oai_resp.tool_calls[0].arguments, {"a": 1})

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

        def fake_post(url, payload, headers, timeout_s):
            self.assertNotIn("gem-secret-key", url)
            self.assertEqual(headers["x-goog-api-key"], "gem-secret-key")
            return {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}

        gem_sync = GeminiProvider(model="gemini-2.5-flash", api_key="gem-secret-key", http_post=fake_post)
        self.assertEqual(gem_sync.generate([Message(role="user", content="hi")], []).content, "ok")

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

    def test_multimodal_attachments_serialization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "shot.png"
            img_path.write_bytes(b"\x89PNG\r\n\x1a\n")
            att_file = Attachment.from_file(img_path)
            self.assertEqual(att_file.media_type, "image/png")
            att_url = Attachment(media_type="image/jpeg", url="https://example.com/a.jpg")
            msg = Message(role="user", content="Describe", attachments=[att_file, att_url])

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

    def test_runner_preserves_multimodal_attachments_and_router_caps_events(self) -> None:
        seen_attachments: list[list[Attachment]] = []

        class InspectAttachmentsProvider(MockProvider):
            def generate(self, messages, tools):
                user_msg = next(m for m in messages if m.role == "user")
                seen_attachments.append(list(user_msg.attachments))
                return ModelResponse(content="received image")

        att = Attachment(media_type="image/png", url="https://example.com/a.png")
        runner = AgentRunner(provider=InspectAttachmentsProvider(), tools=ToolRegistry(), system_prompt="sys", trace_dir=None)
        res = runner.run("Look at this", attachments=[att])
        self.assertEqual(res.final_output, "received image")
        self.assertEqual(len(seen_attachments[0]), 1)
        self.assertEqual(seen_attachments[0][0].url, "https://example.com/a.png")

        class AlwaysFail(MockProvider):
            def generate(self, messages, tools):
                raise ProviderHTTPError(503, "https://p.example", "down")

        router = ProviderRouter(
            [AlwaysFail(), MockProvider(scripted_responses=[ModelResponse(content="ok")] * 5)],
            failure_threshold=10,
            max_fallback_events=2,
        )
        for idx in range(4):
            router.generate([Message(role="user", content=str(idx))], [])
        self.assertEqual(len(router.fallback_events), 2)

    def test_retry_after_http_date_sse_spacing_and_provider_error_frames(self) -> None:
        self.assertEqual(_parse_retry_after({"Retry-After": "2.5"}), 2.5)
        future_dt = datetime.now(timezone.utc) + timedelta(seconds=10)
        parsed_sec = _parse_retry_after({"Retry-After": format_datetime(future_dt)})
        self.assertIsNotNone(parsed_sec)
        self.assertGreater(parsed_sec, 0.0)
        self.assertLessEqual(parsed_sec, 12.0)

        # W3C SSE spec strips only a single leading space after 'data:'
        class _FakeSSEResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        raw_sse = b"data:   indented\n\ndata:second\n\n"
        with mock.patch("urllib.request.urlopen", return_value=_FakeSSEResp(raw_sse)):
            events = list(post_sse("https://example.com/sse", {}, {}))
        self.assertEqual(events, [(None, "  indented"), (None, "second")])

        # Anthropic overloaded_error stream event -> retryable HTTP 529
        def fake_ant_err(url, payload, headers, timeout_s):
            yield "error", json.dumps({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})

        ant = AnthropicProvider(api_key="k", http_stream=fake_ant_err)
        with self.assertRaises(ProviderHTTPError) as ant_ctx:
            list(ant.generate_stream([Message(role="user", content="hi")], []))
        self.assertEqual(ant_ctx.exception.status_code, 529)
        self.assertTrue(ant_ctx.exception.retryable)

        # OpenAI & Gemini SSE embedded errors -> ProviderHTTPError
        oai = OpenAICompatProvider(
            model="gpt-4o",
            api_key="k",
            http_stream=lambda *a: iter([(None, json.dumps({"error": {"message": "bad upstream"}}))]),
        )
        with self.assertRaises(ProviderHTTPError):
            list(oai.generate_stream([Message(role="user", content="hi")], []))

        gem = GeminiProvider(
            model="gemini-2.5-flash",
            api_key="k",
            http_stream=lambda *a: iter([(None, json.dumps({"error": {"code": 503, "message": "unavailable"}}))]),
        )
        with self.assertRaises(ProviderHTTPError) as gem_ctx:
            list(gem.generate_stream([Message(role="user", content="hi")], []))
        self.assertEqual(gem_ctx.exception.status_code, 503)


if __name__ == "__main__":
    unittest.main()
