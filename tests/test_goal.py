"""Unattended Autonomous Goal Mode (GoalRunner, verifiers, stores, HTTP /v1/goals, and CLI) tests."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from urllib import error as urllib_error, request as urllib_request

from agent_harness import (
    AgentRunner,
    CallbackOutputSink,
    CancelToken,
    CostLedger,
    FileGoalStore,
    FileSessionStore,
    GoalCheckResult,
    GoalRunner,
    GoalSpec,
    HarnessHTTPServer,
    MemoryGoalStore,
    MemorySessionStore,
    Message,
    MockProvider,
    ModelPricing,
    ModelResponse,
    PolicyHook,
    ToolCall,
    ToolRegistry,
    Usage,
    command_verifier,
    done_marker_verifier,
    file_exists_verifier,
    tool,
)
from agent_harness.cli import main as cli_main


class TestGoalMode(unittest.TestCase):
    def test_multicycle_convergence_with_gap_feedback(self) -> None:
        prompts_seen: list[str] = []

        class ConvergingProvider(MockProvider):
            def generate(self, messages, tools):
                last_user = next(m.content for m in reversed(messages) if m.role == "user")
                prompts_seen.append(last_user)
                if len(prompts_seen) == 1:
                    return ModelResponse(content="cycle 1 partial draft", usage=Usage(10, 5, 15))
                return ModelResponse(content="cycle 2 fixed! GOAL_COMPLETE", usage=Usage(12, 6, 18))

        def custom_verifier(res, _state):
            if "GOAL_COMPLETE" in res.final_output:
                return GoalCheckResult(passed=True, detail="all checks green")
            return GoalCheckResult(passed=False, detail="missing fix in cycle 1", progress_signature="c1")

        runner = AgentRunner(provider=ConvergingProvider(), tools=ToolRegistry(), system_prompt="sys", trace_dir=None)
        goal_runner = GoalRunner(runner, verifier=custom_verifier)
        state = goal_runner.run(GoalSpec(objective="Converge task", max_cycles=5))

        self.assertEqual(state.status, "achieved")
        self.assertEqual(state.cycles_completed, 2)
        self.assertEqual(state.total_tokens, 33)
        self.assertEqual(len(state.history), 2)
        self.assertFalse(state.history[0].verified)
        self.assertTrue(state.history[1].verified)
        self.assertIn("missing fix in cycle 1", prompts_seen[1])

    def test_checkpoint_recovery_across_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            g_store = FileGoalStore(Path(tmp) / "goals")
            s_store = FileSessionStore(Path(tmp) / "sessions")
            token = CancelToken()

            runner1 = AgentRunner(
                provider=MockProvider(scripted_responses=[ModelResponse(content="step1 done")]),
                tools=ToolRegistry(),
                system_prompt="sys",
                trace_dir=None,
            )

            def _cancel_after_first(_st, _res):
                token.cancel("simulated shutdown")

            gr1 = GoalRunner(runner1, goal_store=g_store, session_store=s_store, on_cycle=_cancel_after_first)
            st1 = gr1.run(GoalSpec(goal_id="g-restart", objective="Long job", max_cycles=5), cancel_token=token)
            self.assertEqual(st1.status, "cancelled")
            self.assertEqual(st1.cycles_completed, 1)

            # Simulate fresh process reloading from disk stores
            g_store2 = FileGoalStore(Path(tmp) / "goals")
            s_store2 = FileSessionStore(Path(tmp) / "sessions")
            runner2 = AgentRunner(
                provider=MockProvider(scripted_responses=[ModelResponse(content="finished GOAL_COMPLETE")]),
                tools=ToolRegistry(),
                system_prompt="sys",
                trace_dir=None,
            )
            gr2 = GoalRunner(runner2, goal_store=g_store2, session_store=s_store2)
            st2 = gr2.resume("g-restart")
            self.assertEqual(st2.status, "achieved")
            self.assertEqual(st2.cycles_completed, 2)
            self.assertEqual(len(g_store2.list_states()), 1)

    def test_stall_budget_timeout_and_cancel_cooldown(self) -> None:
        # 1. Stall detection when output repeats identically
        runner_stall = AgentRunner(
            provider=MockProvider(scripted_responses=[ModelResponse(content="stuck")] * 5),
            tools=ToolRegistry(),
            system_prompt="sys",
            trace_dir=None,
        )
        gr_stall = GoalRunner(runner_stall)
        st_stall = gr_stall.run(GoalSpec(objective="Stall test", max_cycles=10, max_stall_cycles=2))
        self.assertEqual(st_stall.status, "stalled")
        self.assertEqual(st_stall.cycles_completed, 3)

        # 2. Cumulative cost/token budget exceeded
        runner_cost = AgentRunner(
            provider=MockProvider(
                scripted_responses=[
                    ModelResponse(content="work", usage=Usage(prompt_tokens=1_000_000, completion_tokens=0, total_tokens=1_000_000))
                ]
            ),
            tools=ToolRegistry(),
            system_prompt="sys",
            cost_ledger=CostLedger({"mock:demo": ModelPricing(1.0, 1.0)}),
            trace_dir=None,
        )
        st_budget = GoalRunner(runner_cost).run(GoalSpec(objective="Budget", max_cycles=5, max_cost_usd=0.5))
        self.assertEqual(st_budget.status, "budget_exceeded")
        self.assertEqual(st_budget.cycles_completed, 1)

        # 3. Wall-clock timeout & cancel-aware cooldown sleep
        runner_wall = AgentRunner(
            provider=MockProvider(scripted_responses=[ModelResponse(content="tick")] * 5),
            tools=ToolRegistry(),
            system_prompt="sys",
            trace_dir=None,
        )
        st_wall = GoalRunner(runner_wall).run(
            GoalSpec(objective="Wall", max_cycles=10, max_wall_seconds=0.05, cooldown_s=0.04, max_stall_cycles=10)
        )
        self.assertEqual(st_wall.status, "timeout")

        # Cooldown of 10s must abort promptly when cancelled
        token = CancelToken()

        def _cancel_soon():
            time.sleep(0.08)
            token.cancel("abort cooldown")

        t0 = time.perf_counter()
        threading.Thread(target=_cancel_soon, daemon=True).start()
        st_cd = GoalRunner(
            AgentRunner(
                provider=MockProvider(scripted_responses=[ModelResponse(content="step")] * 2),
                tools=ToolRegistry(),
                system_prompt="sys",
                trace_dir=None,
            )
        ).run(GoalSpec(objective="Cooldown", max_cycles=3, cooldown_s=10.0), cancel_token=token)
        self.assertEqual(st_cd.status, "cancelled")
        self.assertLess(time.perf_counter() - t0, 1.5)

    def test_unattended_hitl_pause_and_goal_resume(self) -> None:
        @tool(description="Deploy build.", dangerous=True)
        def deploy() -> str:
            return "deployed_ok"

        provider = MockProvider(
            scripted_responses=[
                ModelResponse(tool_calls=[ToolCall(id="1", name="deploy", arguments={})]),
                ModelResponse(content="Deployment verified! GOAL_COMPLETE"),
            ]
        )
        runner = AgentRunner(
            provider=provider,
            tools=ToolRegistry([deploy]),
            system_prompt="sys",
            hooks=[PolicyHook(require_approval_for_dangerous=True)],
            session_store=MemorySessionStore(),
            trace_dir=None,
        )
        gr = GoalRunner(runner)
        paused = gr.run(GoalSpec(goal_id="g-hitl", objective="Deploy safely", max_cycles=4))
        self.assertEqual(paused.status, "waiting_approval")

        with self.assertRaises(ValueError):
            gr.resume("g-hitl")

        resumed = gr.resume("g-hitl", approved=True, approver_note="LGTM")
        self.assertEqual(resumed.status, "achieved")
        self.assertIn("GOAL_COMPLETE", resumed.last_output)

    def test_builtin_verifiers_and_periodic_progress_sinks(self) -> None:
        notifications: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "out.txt"
            artifact.write_text("hello world", encoding="utf-8")

            f_ver = file_exists_verifier([artifact], must_contain={artifact: "hello"})
            self.assertTrue(f_ver(MockProvider().generate([Message(role="user", content="x")], []), gr_state := GoalRunner(
                AgentRunner(provider=MockProvider(), tools=ToolRegistry(), system_prompt="s", trace_dir=None)
            ).run(GoalSpec(objective="m", max_cycles=1))).passed)

            c_ok = command_verifier([sys.executable, "-c", "print('ok')"], cwd=tmp)
            self.assertTrue(c_ok(ModelResponse(), gr_state).passed)  # type: ignore[arg-type]
            c_fail = command_verifier([sys.executable, "-c", "import sys; sys.exit(2)"], cwd=tmp)
            self.assertFalse(c_fail(ModelResponse(), gr_state).passed)  # type: ignore[arg-type]

            d_ver = done_marker_verifier("DONE_NOW")
            runner = AgentRunner(
                provider=MockProvider(
                    scripted_responses=[
                        ModelResponse(content="working 1"),
                        ModelResponse(content="working 2 DONE_NOW"),
                    ]
                ),
                tools=ToolRegistry(),
                system_prompt="sys",
                trace_dir=None,
            )
            gr = GoalRunner(
                runner,
                verifier=d_ver,
                progress_sinks=[CallbackOutputSink(lambda res: notifications.append(res.stopped_reason) or "sent")],
            )
            res_state = gr.run(GoalSpec(objective="Notify", max_cycles=4, progress_every=1))
            self.assertEqual(res_state.status, "achieved")
            self.assertEqual(len(notifications), 2)
            self.assertEqual(notifications[-1], "achieved")

    def test_http_server_goals_lifecycle_tenant_isolation_and_metrics(self) -> None:
        entered = threading.Event()
        release = threading.Event()
        calls = {"n": 0}

        class ControlledGoalProvider(MockProvider):
            def generate(self, messages, tools):
                calls["n"] += 1
                if calls["n"] == 1:
                    entered.set()
                    release.wait(timeout=3.0)
                    return ModelResponse(content="cycle 1 progress")
                return ModelResponse(content="finished GOAL_COMPLETE")

        runner = AgentRunner(provider=ControlledGoalProvider(), tools=ToolRegistry(), system_prompt="sys", trace_dir=None)
        goal_store = MemoryGoalStore()
        server = HarnessHTTPServer(runner, host="127.0.0.1", port=0, api_key="secret", goal_store=goal_store)
        host, port = server.start_background()
        base = f"http://{host}:{port}"
        headers_a = {
            "Content-Type": "application/json",
            "Authorization": "Bearer secret",
            "X-Tenant-ID": "tenant-a",
            "X-Request-ID": "req-goal-1",
        }
        headers_b = {
            "Content-Type": "application/json",
            "Authorization": "Bearer secret",
            "X-Tenant-ID": "tenant-b",
        }

        try:
            start_req = urllib_request.Request(
                f"{base}/v1/goals",
                data=json.dumps({
                    "goal_id": "http-goal-1",
                    "objective": "Finish work",
                    "max_cycles": 3,
                    "context": {"tenant_id": "tenant-a", "user_id": "u1"},
                }).encode("utf-8"),
                headers=headers_a,
                method="POST",
            )
            with urllib_request.urlopen(start_req, timeout=5) as resp:
                self.assertEqual(resp.status, 202)
                self.assertEqual(resp.headers.get("X-Request-ID"), "req-goal-1")
                created = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(created["goal_id"], "http-goal-1")
            self.assertEqual(created["status"], "running")

            self.assertTrue(entered.wait(timeout=2.0))

            # Metrics gauge shows 1 active goal
            with urllib_request.urlopen(f"{base}/metrics", timeout=5) as resp:
                metrics_txt = resp.read().decode("utf-8")
            self.assertIn("agent_harness_goals_active 1", metrics_txt)

            # Tenant B gets 403 on GET /v1/goals/http-goal-1
            with self.assertRaises(urllib_error.HTTPError) as err_403:
                urllib_request.urlopen(
                    urllib_request.Request(f"{base}/v1/goals/http-goal-1", headers=headers_b),
                    timeout=5,
                )
            self.assertEqual(err_403.exception.code, 403)

            # Cancel while paused inside cycle 1, then release cycle 1
            cancel_req = urllib_request.Request(
                f"{base}/v1/goals/http-goal-1/cancel",
                data=json.dumps({"reason": "pause for test", "context": {"tenant_id": "tenant-a"}}).encode("utf-8"),
                headers=headers_a,
                method="POST",
            )
            with urllib_request.urlopen(cancel_req, timeout=5) as resp:
                self.assertTrue(json.loads(resp.read().decode("utf-8"))["cancelled"])

            release.set()

            # Poll GET /v1/goals/http-goal-1 until cancelled settles
            deadline = time.monotonic() + 3.0
            polled = {}
            while time.monotonic() < deadline:
                with urllib_request.urlopen(
                    urllib_request.Request(f"{base}/v1/goals/http-goal-1", headers=headers_a),
                    timeout=5,
                ) as resp:
                    polled = json.loads(resp.read().decode("utf-8"))
                if polled["status"] == "cancelled":
                    break
                time.sleep(0.05)
            self.assertEqual(polled["status"], "cancelled")

            # Resume cancelled goal via POST /v1/goals/http-goal-1/resume -> achieves on cycle 2
            res_req = urllib_request.Request(
                f"{base}/v1/goals/http-goal-1/resume",
                data=json.dumps({"extra_cycles": 2, "context": {"tenant_id": "tenant-a"}}).encode("utf-8"),
                headers=headers_a,
                method="POST",
            )
            with urllib_request.urlopen(res_req, timeout=5) as resp:
                self.assertEqual(resp.status, 202)

            deadline = time.monotonic() + 3.0
            final_state = {}
            while time.monotonic() < deadline:
                with urllib_request.urlopen(
                    urllib_request.Request(f"{base}/v1/goals?tenant_id=tenant-a", headers={"Authorization": "Bearer secret"}),
                    timeout=5,
                ) as resp:
                    items = json.loads(resp.read().decode("utf-8"))["goals"]
                final_state = items[0]
                if final_state["status"] == "achieved":
                    break
                time.sleep(0.05)
            self.assertEqual(final_state["status"], "achieved")
        finally:
            release.set()
            server.stop()

    def test_cli_goal_and_resume_goal_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            g_dir = Path(tmp) / "goals"
            rc_fail = cli_main(
                [
                    "--branch", "general",
                    "--provider", "mock",
                    "--workspace", tmp,
                    "--trace-dir", str(Path(tmp) / "traces"),
                    "--goal",
                    "--goal-store", str(g_dir),
                    "--max-cycles", "1",
                    "--verify-cmd", f"{sys.executable} -c \"import sys; sys.exit(1)\"",
                    "--quiet",
                    "Do initial cycle",
                ]
            )
            self.assertEqual(rc_fail, 1)
            saved_files = list(g_dir.glob("*.goal.json"))
            self.assertEqual(len(saved_files), 1)
            goal_id = saved_files[0].name.removesuffix(".goal.json")

            rc_ok = cli_main(
                [
                    "--branch", "general",
                    "--provider", "mock",
                    "--workspace", tmp,
                    "--trace-dir", str(Path(tmp) / "traces"),
                    "--resume-goal", goal_id,
                    "--goal-store", str(g_dir),
                    "--max-cycles", "2",
                    "--verify-cmd", f"{sys.executable} -c \"print('verified')\"",
                    "--quiet",
                ]
            )
            self.assertEqual(rc_ok, 0)


if __name__ == "__main__":
    unittest.main()
