"""Core runtime, tools, context, subagent, skills, MCP, and evals tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Annotated, Literal
import unittest

from agent_harness import (
    AgentRunner,
    ConfirmDangerousToolHook,
    ContextManager,
    EvalCase,
    EvalReport,
    EvalSuite,
    Event,
    FileArtifactStore,
    FileSessionStore,
    MemoryArtifactStore,
    MemoryTraceSink,
    Message,
    MockProvider,
    ModelResponse,
    ProviderHTTPError,
    RunContext,
    Session,
    SkillRegistry,
    StdioMCPClient,
    SubagentConfig,
    SuiteCase,
    ToolCall,
    ToolRegistry,
    Usage,
    compare_reports,
    create_artifact_read_tool,
    create_subagent_tool,
    extract_json,
    format_trace_summary,
    get_current_context,
    make_llm_compactor,
    summarize_messages,
    tool,
    truncate_output,
    validate_json_schema,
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
        barrier = threading.Barrier(2, timeout=1.0)

        @tool(description="Concurrent read tool.")
        def slow_read(tag: str) -> str:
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
        self.assertEqual(side_effects, ["read:a"])
        tool_outputs = [m.content for m in res_dry.messages if m.role == "tool"]
        self.assertIn("[DRY RUN]", tool_outputs[1])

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

    def test_output_truncation_finish_reason_length_visibility(self) -> None:
        provider = MockProvider(scripted_responses=[ModelResponse(content="Partial...", finish_reason="length")])
        runner = AgentRunner(provider=provider, tools=ToolRegistry(), system_prompt="sys", trace_dir=None)
        res = runner.run("write essay")
        self.assertEqual(res.stopped_reason, "completed")
        self.assertEqual(res.finish_reason, "length")
        self.assertTrue(res.truncated)

    def test_file_session_store_concurrent_atomic_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = FileSessionStore(tmp)

            def _write_read(idx: int) -> None:
                s = Session(session_id="shared-sess", branch="general", tenant_id="t1", messages=[Message(role="user", content=f"msg-{idx}")])
                store.save(s)
                loaded = store.load("shared-sess")
                self.assertIsNotNone(loaded)
                self.assertEqual(loaded.tenant_id, "t1")

            with ThreadPoolExecutor(max_workers=6) as pool:
                list(pool.map(_write_read, range(12)))
            leftover_tmps = list(Path(tmp).glob("*.tmp"))
            self.assertEqual(leftover_tmps, [])


class TestExtensions(unittest.TestCase):
    def test_subagent_context_propagation_allowed_branches_and_max_depth(self) -> None:
        child_provider = MockProvider()
        sink = MemoryTraceSink()
        sub_tool = create_subagent_tool(
            child_provider,
            config=SubagentConfig(max_depth=2, default_max_steps=4, allowed_branches=("general", "research")),
            trace_sink=sink,
        )

        parent_provider = MockProvider(
            scripted_responses=[
                ModelResponse(tool_calls=[ToolCall(id="1", name="spawn_subagent", arguments={"task": "Compute 24*7", "branch": "general"})]),
                ModelResponse(content="Parent integrated subagent output."),
            ]
        )
        ctx = RunContext(tenant_id="ent-01", user_id="mgr-1", trace_id="trace-shared-1", roles=("admin",))
        runner = AgentRunner(provider=parent_provider, tools=ToolRegistry([sub_tool]), system_prompt="parent", trace_sink=sink)
        res = runner.run("delegate", context=ctx)
        self.assertEqual(res.stopped_reason, "completed")
        tool_out = json.loads(next(m for m in res.messages if m.role == "tool").content)
        self.assertEqual(tool_out["branch"], "general")
        self.assertEqual(tool_out["depth"], 1)

        child_events = [
            ev
            for run_events in sink._events.values()
            for ev in run_events
            if ev["event"] == "run_start" and ev["payload"].get("branch") == "general:sub"
        ]
        self.assertEqual(len(child_events), 1)
        self.assertEqual(child_events[0]["payload"]["tenant_id"], "ent-01")
        self.assertEqual(child_events[0]["payload"]["trace_id"], "trace-shared-1")

        reg = ToolRegistry([sub_tool])
        disallowed = reg.execute(ToolCall(id="2", name="spawn_subagent", arguments={"task": "code", "branch": "coding"}), context=ctx)
        self.assertFalse(disallowed.ok)
        self.assertIn("not in allowed_branches", disallowed.output)

        too_deep_ctx = RunContext(tenant_id="ent-01", metadata={"_subagent_depth": 2})
        depth_err = reg.execute(ToolCall(id="3", name="spawn_subagent", arguments={"task": "loop", "branch": "general"}), context=too_deep_ctx)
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
            self.assertIn("Rollback bad deploy", next(m for m in res.messages if m.role == "tool").content)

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
                        "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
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
                SuiteCase(name="case_beta", prompt="p2", expected_substrings=["beta"], max_steps=3),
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

    def test_contextvars_propagation_in_worker_and_parallel_tools(self) -> None:
        observed: list[tuple[str, str]] = []

        @tool(description="Read ambient context.")
        def read_ambient(tag: str) -> str:
            c = get_current_context()
            observed.append((tag, f"{c.tenant_id}:{c.trace_id}"))
            return c.tenant_id

        reg = ToolRegistry([read_ambient])
        direct_ctx = RunContext(tenant_id="tenant-direct", trace_id="trace-d")
        res = reg.execute(ToolCall(id="1", name="read_ambient", arguments={"tag": "direct"}), context=direct_ctx)
        self.assertTrue(res.ok)
        self.assertEqual(res.output, "tenant-direct")

        runner = AgentRunner(
            provider=MockProvider(
                scripted_responses=[
                    ModelResponse(
                        tool_calls=[
                            ToolCall(id="p1", name="read_ambient", arguments={"tag": "par1"}),
                            ToolCall(id="p2", name="read_ambient", arguments={"tag": "par2"}),
                        ]
                    ),
                    ModelResponse(content="done"),
                ]
            ),
            tools=reg,
            system_prompt="sys",
            parallel_tools=True,
            trace_dir=None,
        )
        run_ctx = RunContext(tenant_id="tenant-par", trace_id="trace-p")
        out = runner.run("run parallel", context=run_ctx)
        self.assertEqual(out.stopped_reason, "completed")
        self.assertIn(("direct", "tenant-direct:trace-d"), observed)
        self.assertIn(("par1", "tenant-par:trace-p"), observed)
        self.assertIn(("par2", "tenant-par:trace-p"), observed)

    def test_extract_json_prose_and_extended_schema_validation(self) -> None:
        raw = 'Sure! Here is your result: {"name": "bot_1", "tags": ["a"], "note": null} Hope that helps.'
        extracted = extract_json(raw)
        self.assertEqual(extracted["name"], "bot_1")

        schema = {
            "type": "object",
            "required": ["name", "tags", "note"],
            "additionalProperties": False,
            "properties": {
                "name": {"type": "string", "pattern": r"^[a-z]+_\d+$"},
                "tags": {"type": "array", "minItems": 1, "maxItems": 3, "items": {"type": "string"}},
                "note": {"type": ["string", "null"]},
            },
        }
        self.assertEqual(validate_json_schema(extracted, schema), [])

        bad = {"name": "INVALID", "tags": [], "note": 123, "extra": True}
        errs = validate_json_schema(bad, schema)
        self.assertTrue(any("pattern" in e for e in errs))
        self.assertTrue(any("minItems" in e for e in errs))
        self.assertTrue(any("expected type" in e for e in errs))
        self.assertTrue(any("additional property" in e for e in errs))


if __name__ == "__main__":
    unittest.main()
