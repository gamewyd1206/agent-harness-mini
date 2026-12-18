"""Composable lifecycle hooks for logging, guardrails, and HITL confirmation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .tools import ToolSpec
from .types import Message, ModelResponse, RunContext, ToolCall, ToolResult


@dataclass
class HookDecision:
    allow: bool = True
    reason: str = ""
    action: str = "allow"  # "allow" | "deny" | "require_approval"

    def __post_init__(self) -> None:
        if self.action != "allow":
            self.allow = False
        elif not self.allow:
            self.action = "deny"


class BaseHook:
    def bind_context(self, context: RunContext) -> None:
        pass

    def before_llm(self, step: int, messages: list[Message]) -> None:
        pass

    def after_llm(self, step: int, response: ModelResponse) -> None:
        pass

    def before_tool(self, step: int, call: ToolCall, spec: ToolSpec | None) -> HookDecision:
        return HookDecision(allow=True)

    def after_tool(self, step: int, result: ToolResult) -> None:
        pass


class HookManager:
    def __init__(self, hooks: list[BaseHook] | None = None) -> None:
        self.hooks: list[BaseHook] = list(hooks or [])

    def add(self, hook: BaseHook) -> None:
        self.hooks.append(hook)

    def bind_context(self, context: RunContext) -> None:
        for hook in self.hooks:
            hook.bind_context(context)

    def run_before_llm(self, step: int, messages: list[Message]) -> None:
        for hook in self.hooks:
            hook.before_llm(step, messages)

    def run_after_llm(self, step: int, response: ModelResponse) -> None:
        for hook in self.hooks:
            hook.after_llm(step, response)

    def run_before_tool(self, step: int, call: ToolCall, spec: ToolSpec | None) -> HookDecision:
        for hook in self.hooks:
            decision = hook.before_tool(step, call, spec)
            if not decision.allow:
                return decision
        return HookDecision(allow=True)

    def run_after_tool(self, step: int, result: ToolResult) -> None:
        for hook in self.hooks:
            hook.after_tool(step, result)


class ConfirmDangerousToolHook(BaseHook):
    """Human-in-the-loop guardrail for tools marked dangerous=True."""

    def __init__(
        self,
        approver: Callable[[ToolCall, ToolSpec], bool] | None = None,
        auto_approve: bool = False,
    ) -> None:
        self.approver = approver
        self.auto_approve = auto_approve

    def before_tool(self, step: int, call: ToolCall, spec: ToolSpec | None) -> HookDecision:
        if spec is None or not spec.dangerous or self.auto_approve:
            return HookDecision(allow=True)
        if self.approver is not None:
            approved = self.approver(call, spec)
        else:
            answer = input(f"[HITL] Approve dangerous tool '{call.name}' with args {call.arguments}? [y/N]: ")
            approved = answer.strip().lower() in {"y", "yes"}
        if not approved:
            return HookDecision(allow=False, reason=f"User denied dangerous tool '{call.name}'.")
        return HookDecision(allow=True)


class ConsoleLoggerHook(BaseHook):
    """Compact step-by-step console trace logger."""

    def after_llm(self, step: int, response: ModelResponse) -> None:
        if response.tool_calls:
            names = ", ".join(tc.name for tc in response.tool_calls)
            print(f"[step {step}] LLM -> tool_calls: {names}")
        else:
            preview = response.content.replace("\n", " ")[:120]
            print(f"[step {step}] LLM -> final: {preview}")

    def after_tool(self, step: int, result: ToolResult) -> None:
        status = "OK" if result.ok else ("BLOCKED" if result.blocked else "ERR")
        preview = result.output.replace("\n", " ")[:120]
        print(f"[step {step}] Tool({result.name}) [{status} {result.duration_ms:.1f}ms]: {preview}")
