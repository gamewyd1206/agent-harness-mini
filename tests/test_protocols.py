"""A2A (Agent2Agent Protocol) & A2UI (Agent-to-User Interface Protocol) integration tests."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from urllib import error as urllib_error, request as urllib_request

from agent_harness import (
    A2AClient,
    A2AServerAdapter,
    A2UIComponent,
    A2UIOutputSink,
    A2UISurfaceBuilder,
    A2UIUserAction,
    AgentRunner,
    GoalRunner,
    GoalSpec,
    HarnessHTTPServer,
    MemoryGoalStore,
    MemorySessionStore,
    MockProvider,
    ModelResponse,
    PolicyHook,
    RunContext,
    ToolCall,
    ToolRegistry,
    __version__,
    a2ui_to_jsonl,
    delete_surface_message,
    render_approval_surface,
    render_goal_surface,
    render_result_surface,
    tool,
    validate_a2ui_messages,
)


class TestA2AAndA2UIProtocols(unittest.TestCase):
    def test_a2a_discovery_jsonrpc_stream_and_tenant_isolation(self) -> None:
        @tool(description="Ping remote service")
        def ping_svc(target: str) -> str:
            return f"pong:{target}"

        provider = MockProvider(
            scripted_responses=[
                ModelResponse(tool_calls=[ToolCall(id="1", name="ping_svc", arguments={"target": "db"})]),
                ModelResponse(content="A2A task completed"),
                ModelResponse(content="Alias SendMessage ok"),
                ModelResponse(content="Streamed over A2A SSE"),
            ]
        )
        runner = AgentRunner(provider=provider, tools=ToolRegistry([ping_svc]), system_prompt="Remote expert", trace_dir=None)
        server = HarnessHTTPServer(runner, host="127.0.0.1", port=0, api_key="a2a-secret")
        host, port = server.start_background()
        base = f"http://{host}:{port}"

        try:
            client = A2AClient(base, api_key="a2a-secret", headers={"X-Tenant-ID": "tenant-a"})
            card = client.discover()
            self.assertEqual(card.version, __version__)
            self.assertTrue(card.streaming)
            self.assertEqual(card.skills[0].id, "ping_svc")
            self.assertTrue(card.url.endswith("/a2a"))

            # Compatibility discovery endpoint /.well-known/agent.json also returns card
            with urllib_request.urlopen(f"{base}/.well-known/agent.json", timeout=5) as resp:
                alias_card = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(alias_card["name"], card.name)
            self.assertEqual(alias_card["supportedInterfaces"][0]["protocolBinding"], "JSONRPC")

            # message/send
            task = client.send_message("check db", task_id="task-a2a-1", metadata={"a2ui": True})
            self.assertEqual(task.status.state, "completed")
            self.assertEqual(task.primary_text(), "A2A task completed")
            self.assertTrue(any(a.name == "a2ui-surface" for a in task.artifacts))

            # tasks/get same tenant -> ok
            fetched = client.get_task("task-a2a-1")
            self.assertEqual(fetched.id, "task-a2a-1")
            self.assertEqual(fetched.status.state, "completed")

            # Cross-tenant tasks/get -> JSON-RPC -32003 Forbidden
            client_b = A2AClient(base, api_key="a2a-secret", headers={"X-Tenant-ID": "tenant-b"})
            with self.assertRaises(RuntimeError) as ctx_err:
                client_b.get_task("task-a2a-1")
            self.assertIn("-32003", str(ctx_err.exception))

            # SendMessage alias (v1.0 naming) via adapter directly
            rpc_alias = server.a2a_adapter.handle_jsonrpc(
                {
                    "jsonrpc": "2.0",
                    "id": 9,
                    "method": "SendMessage",
                    "params": {"id": "task-alias", "message": {"role": "user", "parts": [{"type": "text", "text": "hi"}]}},
                },
                context=RunContext(tenant_id="tenant-a"),
            )
            self.assertEqual(rpc_alias["result"]["status"]["state"], "completed")

            # message/stream SSE
            frames = list(client.stream_message("stream hello", task_id="task-stream-1"))
            self.assertEqual(frames[0]["status"]["state"], "working")
            self.assertTrue(any(f.get("kind") == "artifact-update" for f in frames))
            self.assertEqual(frames[-1]["status"]["state"], "completed")
            self.assertTrue(frames[-1]["final"])

            # tasks/cancel
            canceled = client.cancel_task("task-stream-1")
            self.assertEqual(canceled.status.state, "canceled")
        finally:
            server.stop()

    def test_a2a_hitl_input_required_and_client_to_tool_delegation(self) -> None:
        @tool(description="Dangerous op.", dangerous=True)
        def reset_prod() -> str:
            return "reset_done"

        remote_provider = MockProvider(
            scripted_responses=[
                ModelResponse(tool_calls=[ToolCall(id="1", name="reset_prod", arguments={})]),
                ModelResponse(content="Remote agent completed reset"),
                ModelResponse(content="Remote delegate answer"),
            ]
        )
        remote_runner = AgentRunner(
            provider=remote_provider,
            tools=ToolRegistry([reset_prod]),
            system_prompt="Remote specialist",
            hooks=[PolicyHook(require_approval_for_dangerous=True)],
            session_store=MemorySessionStore(),
            trace_dir=None,
        )
        server = HarnessHTTPServer(remote_runner, host="127.0.0.1", port=0)
        host, port = server.start_background()
        base = f"http://{host}:{port}"

        try:
            client = A2AClient(base, headers={"X-Tenant-ID": "t1"})
            client.discover()

            # Step 1: hits dangerous tool -> A2A state == input-required with A2UI approval artifact
            paused_task = client.send_message("run reset", task_id="t-hitl")
            self.assertEqual(paused_task.status.state, "input-required")
            a2ui_art = next(a for a in paused_task.artifacts if a.name == "a2ui-surface")
            self.assertEqual(validate_a2ui_messages(a2ui_art.parts[0].data["a2ui"]), [])

            # Step 2: resume via A2UI userAction inside A2A DataPart
            resumed_task = client.send_message(
                "",
                task_id="t-hitl",
                context_id=paused_task.context_id,
                data={
                    "userAction": {
                        "name": "approve",
                        "surfaceId": f"approval_{paused_task.context_id}",
                        "context": {"session_id": paused_task.context_id, "note": "approved via A2A"},
                    }
                },
            )
            self.assertEqual(resumed_task.status.state, "completed")
            self.assertEqual(resumed_task.primary_text(), "Remote agent completed reset")

            # Step 3: Local AgentRunner mounts remote A2A agent via client.to_tool_spec()
            remote_tool = client.to_tool_spec(name="ask_remote")
            self.assertNotIn("ctx", remote_tool.parameters["properties"])
            local_runner = AgentRunner(
                provider=MockProvider(
                    scripted_responses=[
                        ModelResponse(tool_calls=[ToolCall(id="1", name="ask_remote", arguments={"prompt": "delegate this"})]),
                        ModelResponse(content="Local orchestrated final"),
                    ]
                ),
                tools=ToolRegistry([remote_tool]),
                system_prompt="Local orchestrator",
                trace_dir=None,
            )
            local_res = local_runner.run("coordinate", context=RunContext(tenant_id="t1"))
            self.assertEqual(local_res.stopped_reason, "completed")
            tool_msg = next(m for m in local_res.messages if m.role == "tool")
            self.assertIn("Remote delegate answer", tool_msg.content)
        finally:
            server.stop()

    def test_a2ui_v08_v09_catalog_security_renderers_and_sink(self) -> None:
        # v0.8 surface builder
        b8 = A2UISurfaceBuilder("s1", protocol_version="0.8")
        b8.text("h1", "Status Report", usage_hint="h2")
        b8.text("lbl", "Run")
        b8.button("btn", "lbl", "trigger", context={"id": 1}, primary=True)
        b8.column("root", ["h1", "btn"])
        b8.set_data("count", 42)
        msgs8 = b8.build_messages("root")
        self.assertEqual([list(m.keys())[0] for m in msgs8], ["surfaceUpdate", "dataModelUpdate", "beginRendering"])
        self.assertEqual(validate_a2ui_messages(msgs8), [])
        self.assertIn('"beginRendering"', a2ui_to_jsonl(msgs8))

        # v0.9 surface builder
        b9 = A2UISurfaceBuilder("s2", protocol_version="0.9")
        b9.text("h1", "Hello v0.9")
        b9.card("root", "h1")
        b9.set_data("ok", True)
        msgs9 = b9.build_messages("root")
        self.assertIn("createSurface", msgs9[0])
        self.assertIn("updateComponents", msgs9[1])
        self.assertIn("updateDataModel", msgs9[2])
        self.assertEqual(validate_a2ui_messages(msgs9), [])
        self.assertIn("deleteSurface", delete_surface_message("s2", protocol_version="0.9"))

        # Untrusted component catalog rejection
        untrusted = [
            {
                "surfaceUpdate": {
                    "surfaceId": "bad",
                    "components": [A2UIComponent("x", "RawHTML", {"html": "<script>"}).to_v08_dict()],
                }
            }
        ]
        errs = validate_a2ui_messages(untrusted)
        self.assertTrue(any("untrusted component 'RawHTML'" in e for e in errs))

        # A2UIOutputSink
        with tempfile.TemporaryDirectory() as tmp:
            sink = A2UIOutputSink(Path(tmp) / "{tenant_id}" / "{run_id}.a2ui.jsonl", protocol_version="0.9")
            runner = AgentRunner(
                provider=MockProvider(scripted_responses=[ModelResponse(content="UI Output")]),
                tools=ToolRegistry(),
                system_prompt="sys",
                output_sinks=[sink],
                trace_dir=None,
            )
            res = runner.run("hi", context=RunContext(tenant_id="acme"))
            self.assertTrue(res.deliveries[0].ok)
            written = Path(res.deliveries[0].target).read_text(encoding="utf-8")
            self.assertIn('"createSurface"', written)
            self.assertEqual(validate_a2ui_messages(render_result_surface(res)), [])

    def test_http_a2ui_action_hitl_and_goal_a2ui_format(self) -> None:
        @tool(description="Publish release.", dangerous=True)
        def publish() -> str:
            return "published_v1"

        provider = MockProvider(
            scripted_responses=[
                ModelResponse(tool_calls=[ToolCall(id="1", name="publish", arguments={})]),
                ModelResponse(content="Release completed"),
            ]
        )
        store = MemorySessionStore()
        goal_store = MemoryGoalStore()
        runner = AgentRunner(
            provider=provider,
            tools=ToolRegistry([publish]),
            system_prompt="sys",
            hooks=[PolicyHook(require_approval_for_dangerous=True)],
            session_store=store,
            trace_dir=None,
        )
        server = HarnessHTTPServer(runner, host="127.0.0.1", port=0, goal_store=goal_store)
        host, port = server.start_background()
        base = f"http://{host}:{port}"

        try:
            # 1. Trigger waiting_approval on /v1/runs
            run_req = urllib_request.Request(
                f"{base}/v1/runs",
                data=json.dumps({
                    "prompt": "publish",
                    "session_id": "ui-sess-1",
                    "context": {"tenant_id": "t-ui"},
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib_request.urlopen(run_req, timeout=5) as resp:
                run_data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(run_data["stopped_reason"], "waiting_approval")

            # Check render_approval_surface validity
            sess = store.load("ui-sess-1")
            assert sess is not None and sess.pending_approval is not None
            approval_msgs = render_approval_surface(sess.pending_approval, session_id="ui-sess-1")
            self.assertEqual(validate_a2ui_messages(approval_msgs), [])

            # 2. Wrong tenant calling /v1/a2ui/action -> 403
            bad_action = A2UIUserAction(name="approve", surface_id="approval_ui-sess-1", context={"session_id": "ui-sess-1"}).to_dict()
            with self.assertRaises(urllib_error.HTTPError) as err_403:
                urllib_request.urlopen(
                    urllib_request.Request(
                        f"{base}/v1/a2ui/action",
                        data=json.dumps(bad_action).encode("utf-8"),
                        headers={"Content-Type": "application/json", "X-Tenant-ID": "other-tenant"},
                        method="POST",
                    ),
                    timeout=5,
                )
            self.assertEqual(err_403.exception.code, 403)

            # 3. Matching tenant approves via /v1/a2ui/action -> resumes and returns A2UI result surface
            with urllib_request.urlopen(
                urllib_request.Request(
                    f"{base}/v1/a2ui/action",
                    data=json.dumps(bad_action).encode("utf-8"),
                    headers={"Content-Type": "application/json", "X-Tenant-ID": "t-ui"},
                    method="POST",
                ),
                timeout=5,
            ) as resp:
                action_resp = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(action_resp["result"]["stopped_reason"], "completed")
            self.assertEqual(action_resp["result"]["final_output"], "Release completed")
            self.assertEqual(validate_a2ui_messages(action_resp["messages"]), [])

            # 4. GET /v1/goals/{id}?format=a2ui renders GoalState as valid A2UI surface
            gr = GoalRunner(
                AgentRunner(provider=MockProvider(scripted_responses=[ModelResponse(content="ok GOAL_COMPLETE")]), tools=ToolRegistry(), system_prompt="s", trace_dir=None),
                goal_store=goal_store,
            )
            g_state = gr.run(GoalSpec(goal_id="g-ui-1", objective="Check UI", max_cycles=2), context=RunContext(tenant_id="t-ui"))
            self.assertEqual(validate_a2ui_messages(render_goal_surface(g_state)), [])
            with urllib_request.urlopen(
                urllib_request.Request(f"{base}/v1/goals/g-ui-1?format=a2ui", headers={"X-Tenant-ID": "t-ui"}),
                timeout=5,
            ) as resp:
                goal_a2ui = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(goal_a2ui["goal"]["status"], "achieved")
            self.assertEqual(validate_a2ui_messages(goal_a2ui["messages"]), [])
        finally:
            server.stop()


if __name__ == "__main__":
    unittest.main()
