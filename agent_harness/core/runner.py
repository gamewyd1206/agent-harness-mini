"""Minimal, transparent agent execution loop."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import time
from typing import Any, Callable
from urllib import error as urllib_error
import uuid
from pathlib import Path

from ..providers.base import BaseProvider, ProviderHTTPError
from .context import ContextManager
from .hooks import BaseHook, HookDecision, HookManager
from .session import Session
from .tools import ToolRegistry
from .trace import TraceRecorder
from .types import Event, Message, RunResult, ToolCall, ToolResult, Usage


class AgentRunner:
    """Executes the LLM <-> Tool loop with retries, loop detection, hooks, budgets, and tracing."""

    def __init__(
        self,
        provider: BaseProvider,
        tools: ToolRegistry,
        system_prompt: str,
        *,
        branch_name: str = "general",
        max_steps: int = 10,
        max_retries: int = 2,
        max_context_tokens: int = 12000,
        max_total_tokens: int | None = None,
        parallel_tools: bool = True,
        hooks: list[BaseHook] | None = None,
        trace_dir: str | Path | None = "traces",
    ) -> None:
        self.provider = provider
        self.tools = tools
        self.system_prompt = system_prompt
        self.branch_name = branch_name
        self.max_steps = max_steps
        self.max_retries = max_retries
        self.max_context_tokens = max_context_tokens
        self.max_total_tokens = max_total_tokens
        self.parallel_tools = parallel_tools
        self.hooks = HookManager(hooks)
        self.trace_dir = trace_dir

    @staticmethod
    def _is_retryable_error(exc: Exception) -> bool:
        if isinstance(exc, ProviderHTTPError):
            return exc.retryable
        return isinstance(exc, (urllib_error.URLError, TimeoutError, ConnectionError))

    def _call_provider_with_retry(self, messages: list[Message]):
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self.provider.generate(messages, self.tools.list_specs())
            except Exception as exc:
                last_err = exc
                if attempt >= self.max_retries or not self._is_retryable_error(exc):
                    raise
                if isinstance(exc, ProviderHTTPError) and exc.retry_after is not None:
                    delay = min(exc.retry_after, 10.0)
                else:
                    delay = 0.2 * (2 ** attempt)
                time.sleep(delay)
        assert last_err is not None
        raise last_err

    def _execute_tool_batch(
        self,
        step: int,
        calls: list[ToolCall],
        emit: Callable[..., None],
    ) -> list[ToolResult]:
        can_parallel = (
            self.parallel_tools
            and len(calls) > 1
            and all((spec := self.tools.get(c.name)) is not None and not spec.dangerous for c in calls)
        )
        if not can_parallel:
            results: list[ToolResult] = []
            for call in calls:
                spec = self.tools.get(call.name)
                decision = self.hooks.run_before_tool(step, call, spec)
                emit("tool_start", step=step, name=call.name, arguments=call.arguments)
                if not decision.allow:
                    res = ToolResult(
                        tool_call_id=call.id,
                        name=call.name,
                        output=f"Blocked by guardrail: {decision.reason}",
                        ok=False,
                        blocked=True,
                    )
                else:
                    res = self.tools.execute(call)
                self.hooks.run_after_tool(step, res)
                emit("tool_end", step=step, name=res.name, ok=res.ok, blocked=res.blocked, duration_ms=res.duration_ms)
                results.append(res)
            return results

        decisions: list[HookDecision] = []
        for call in calls:
            spec = self.tools.get(call.name)
            decisions.append(self.hooks.run_before_tool(step, call, spec))
            emit("tool_start", step=step, name=call.name, arguments=call.arguments)

        results_by_idx: dict[int, ToolResult] = {}
        allowed_indices = [idx for idx, dec in enumerate(decisions) if dec.allow]

        if allowed_indices:
            with ThreadPoolExecutor(max_workers=min(4, len(allowed_indices))) as pool:
                future_map = {
                    idx: pool.submit(self.tools.execute, calls[idx])
                    for idx in allowed_indices
                }
                for idx, future in future_map.items():
                    results_by_idx[idx] = future.result()

        ordered: list[ToolResult] = []
        for idx, call in enumerate(calls):
            dec = decisions[idx]
            if not dec.allow:
                res = ToolResult(
                    tool_call_id=call.id,
                    name=call.name,
                    output=f"Blocked by guardrail: {dec.reason}",
                    ok=False,
                    blocked=True,
                )
            else:
                res = results_by_idx[idx]
            self.hooks.run_after_tool(step, res)
            emit("tool_end", step=step, name=res.name, ok=res.ok, blocked=res.blocked, duration_ms=res.duration_ms)
            ordered.append(res)
        return ordered

    def run(
        self,
        user_prompt: str,
        *,
        session: Session | None = None,
        on_event: Callable[[Event], None] | None = None,
    ) -> RunResult:
        run_id = f"{self.branch_name}_{uuid.uuid4().hex[:8]}"
        context = ContextManager(
            self.system_prompt,
            max_tokens=self.max_context_tokens,
            initial_messages=session.history() if session is not None else None,
        )
        context.add(Message(role="user", content=user_prompt))

        def emit(event_type: str, step: int = 0, **data: Any) -> None:
            if on_event is not None:
                on_event(Event(type=event_type, step=step, data=data))

        recorder = TraceRecorder(self.trace_dir, run_id) if self.trace_dir else None
        if recorder:
            recorder.record(
                "run_start",
                {
                    "run_id": run_id,
                    "branch": self.branch_name,
                    "provider": self.provider.name,
                    "user_prompt": user_prompt,
                    "tools": self.tools.names(),
                },
            )
        emit("run_start", step=0, run_id=run_id, branch=self.branch_name, provider=self.provider.name)

        total_usage = Usage()
        recent_signatures: list[str] = []
        final_output = ""
        stopped_reason = "max_steps"
        steps_taken = 0

        for step in range(1, self.max_steps + 1):
            steps_taken = step
            msgs = context.messages()
            self.hooks.run_before_llm(step, msgs)

            try:
                response = self._call_provider_with_retry(msgs)
            except Exception as exc:
                stopped_reason = "error"
                final_output = f"Provider error: {type(exc).__name__}: {exc}"
                if recorder:
                    recorder.record("error", {"step": step, "error": final_output})
                emit("error", step=step, error=final_output)
                break

            total_usage.add(response.usage)
            self.hooks.run_after_llm(step, response)

            if recorder:
                recorder.record(
                    "llm_response",
                    {
                        "step": step,
                        "content": response.content,
                        "tool_calls": [
                            {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                            for tc in response.tool_calls
                        ],
                        "usage": {
                            "prompt_tokens": response.usage.prompt_tokens,
                            "completion_tokens": response.usage.completion_tokens,
                            "total_tokens": response.usage.total_tokens,
                        },
                    },
                )
            emit(
                "llm_response",
                step=step,
                content=response.content,
                tool_calls=[tc.name for tc in response.tool_calls],
                total_tokens=total_usage.total_tokens,
            )

            if self.max_total_tokens is not None and total_usage.total_tokens > self.max_total_tokens:
                stopped_reason = "budget_exceeded"
                final_output = (
                    response.content
                    or f"Stopped early: token budget exceeded ({total_usage.total_tokens} > {self.max_total_tokens})."
                )
                if recorder:
                    recorder.record(
                        "budget_exceeded",
                        {
                            "step": step,
                            "total_tokens": total_usage.total_tokens,
                            "max_total_tokens": self.max_total_tokens,
                        },
                    )
                emit(
                    "budget_exceeded",
                    step=step,
                    total_tokens=total_usage.total_tokens,
                    max_total_tokens=self.max_total_tokens,
                )
                break

            context.add(
                Message(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                )
            )

            if not response.tool_calls:
                final_output = response.content
                stopped_reason = "completed"
                break

            # Loop detection: consecutive identical calls (A, A) or 2-step oscillation (A, B, A, B)
            sig = json.dumps(
                [(tc.name, tc.arguments) for tc in response.tool_calls],
                sort_keys=True,
                ensure_ascii=False,
            )
            recent_signatures.append(sig)
            consec_repeat = len(recent_signatures) >= 2 and recent_signatures[-1] == recent_signatures[-2]
            oscillation = (
                len(recent_signatures) >= 4
                and recent_signatures[-1] == recent_signatures[-3]
                and recent_signatures[-2] == recent_signatures[-4]
            )
            if consec_repeat or oscillation:
                stopped_reason = "loop_detected"
                kind = "oscillating" if oscillation and not consec_repeat else "repeated identical"
                final_output = (
                    response.content
                    or f"Stopped early: {kind} tool call detected ({response.tool_calls[0].name})."
                )
                if recorder:
                    recorder.record("loop_detected", {"step": step, "signature": sig, "kind": kind})
                emit("loop_detected", step=step, kind=kind, tool=response.tool_calls[0].name)
                break

            tool_results = self._execute_tool_batch(step, response.tool_calls, emit)
            for call, result in zip(response.tool_calls, tool_results):
                if recorder:
                    recorder.record(
                        "tool_result",
                        {
                            "step": step,
                            "tool_call_id": result.tool_call_id,
                            "name": result.name,
                            "ok": result.ok,
                            "blocked": result.blocked,
                            "duration_ms": result.duration_ms,
                            "output": result.output,
                        },
                    )
                context.add(
                    Message(
                        role="tool",
                        content=result.output,
                        tool_call_id=call.id,
                        name=call.name,
                    )
                )

        if session is not None:
            session.update(context.messages())

        if recorder:
            recorder.record(
                "run_end",
                {
                    "run_id": run_id,
                    "steps": steps_taken,
                    "stopped_reason": stopped_reason,
                    "total_tokens": total_usage.total_tokens,
                    "final_output": final_output,
                },
            )
        emit("run_end", step=steps_taken, run_id=run_id, stopped_reason=stopped_reason, total_tokens=total_usage.total_tokens)

        return RunResult(
            run_id=run_id,
            branch=self.branch_name,
            provider=self.provider.name,
            final_output=final_output,
            steps=steps_taken,
            stopped_reason=stopped_reason,
            usage=total_usage,
            messages=context.messages(),
            trace_path=str(recorder.path) if recorder else None,
        )
