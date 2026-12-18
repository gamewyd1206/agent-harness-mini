"""Minimal, transparent agent execution loop."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from ..providers.base import BaseProvider
from .context import ContextManager
from .hooks import BaseHook, HookManager
from .tools import ToolRegistry
from .trace import TraceRecorder
from .types import Message, RunResult, ToolResult, Usage


class AgentRunner:
    """Executes the LLM <-> Tool loop with retries, loop detection, hooks, and tracing."""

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
        self.hooks = HookManager(hooks)
        self.trace_dir = trace_dir

    def _call_provider_with_retry(self, messages: list[Message]):
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self.provider.generate(messages, self.tools.list_specs())
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(0.2 * (2 ** attempt))
        assert last_err is not None
        raise last_err

    def run(self, user_prompt: str) -> RunResult:
        run_id = f"{self.branch_name}_{uuid.uuid4().hex[:8]}"
        context = ContextManager(self.system_prompt, max_tokens=self.max_context_tokens)
        context.add(Message(role="user", content=user_prompt))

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

            # Loop detection: same tool call signature repeated twice consecutively
            sig = json.dumps(
                [(tc.name, tc.arguments) for tc in response.tool_calls],
                sort_keys=True,
                ensure_ascii=False,
            )
            recent_signatures.append(sig)
            if len(recent_signatures) >= 2 and recent_signatures[-1] == recent_signatures[-2]:
                stopped_reason = "loop_detected"
                final_output = (
                    response.content
                    or f"Stopped early: repeated identical tool call detected ({response.tool_calls[0].name})."
                )
                if recorder:
                    recorder.record("loop_detected", {"step": step, "signature": sig})
                break

            for call in response.tool_calls:
                spec = self.tools.get(call.name)
                decision = self.hooks.run_before_tool(step, call, spec)
                if not decision.allow:
                    result = ToolResult(
                        tool_call_id=call.id,
                        name=call.name,
                        output=f"Blocked by guardrail: {decision.reason}",
                        ok=False,
                        blocked=True,
                    )
                else:
                    result = self.tools.execute(call)

                self.hooks.run_after_tool(step, result)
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
