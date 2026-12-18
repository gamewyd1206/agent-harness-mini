"""Enterprise policy guardrails (RBAC/tenant/arg rules) and secret/PII redaction hooks."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Callable

from .hooks import BaseHook, HookDecision
from .tools import ToolSpec
from .types import Message, RunContext, ToolCall, ToolResult, get_current_context


_DEFAULT_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}\b"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{12,}"), "Bearer [REDACTED_TOKEN]"),
)
_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def redact_text(
    text: str,
    extra_patterns: list[tuple[str, str]] | None = None,
    *,
    redact_emails: bool = False,
) -> str:
    """Mask API keys, bearer tokens, optional emails, and custom regex patterns in text."""
    if not text:
        return text
    sanitized = text
    for pattern, replacement in _DEFAULT_REDACTION_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    if redact_emails:
        sanitized = _EMAIL_PATTERN.sub("[REDACTED_EMAIL]", sanitized)
    if extra_patterns:
        for raw_pat, replacement in extra_patterns:
            sanitized = re.sub(raw_pat, replacement, sanitized)
    return sanitized


@dataclass
class PolicyRule:
    """Declarative tool authorization rule evaluated in order by PolicyHook."""

    effect: str  # "allow" | "deny" | "require_approval"
    tools: tuple[str, ...] = ()
    roles: tuple[str, ...] = ()
    tenants: tuple[str, ...] = ()
    arg_predicate: Callable[[dict[str, Any]], bool] | None = None
    reason: str = ""

    def __post_init__(self) -> None:
        if self.effect not in {"allow", "deny", "require_approval"}:
            raise ValueError(f"Invalid PolicyRule effect: {self.effect!r}")
        self.tools = tuple(self.tools)
        self.roles = tuple(self.roles)
        self.tenants = tuple(self.tenants)

    def matches(self, context: RunContext, call: ToolCall) -> bool:
        if self.tools and call.name not in self.tools:
            return False
        if self.tenants and context.tenant_id not in self.tenants:
            return False
        if self.roles and not any(role in context.roles for role in self.roles):
            return False
        if self.arg_predicate is not None and not self.arg_predicate(call.arguments):
            return False
        return True


class PolicyHook(BaseHook):
    """Evaluates ordered RBAC/tenant/argument rules and dangerous tool pause-for-approval gates."""

    def __init__(
        self,
        rules: list[PolicyRule] | None = None,
        *,
        require_approval_for_dangerous: bool = True,
    ) -> None:
        self.rules = list(rules or [])
        self.require_approval_for_dangerous = require_approval_for_dangerous
        self._context = RunContext()

    def bind_context(self, context: RunContext) -> None:
        self._context = context

    def before_tool(self, step: int, call: ToolCall, spec: ToolSpec | None) -> HookDecision:
        active_ctx = get_current_context(default=self._context)
        for rule in self.rules:
            if rule.matches(active_ctx, call):
                return HookDecision(
                    allow=(rule.effect == "allow"),
                    action=rule.effect,
                    reason=rule.reason or f"Matched policy rule ({rule.effect}) for '{call.name}'.",
                )
        if self.require_approval_for_dangerous and spec is not None and spec.dangerous:
            return HookDecision(
                allow=False,
                action="require_approval",
                reason=f"Approval required for dangerous tool '{call.name}'.",
            )
        return HookDecision(allow=True)


class RedactionHook(BaseHook):
    """Sanitizes secrets and optional PII before LLM calls and after tool outputs."""

    def __init__(
        self,
        *,
        extra_patterns: list[tuple[str, str]] | None = None,
        redact_emails: bool = False,
    ) -> None:
        self.extra_patterns = list(extra_patterns or [])
        self.redact_emails = redact_emails

    def _clean(self, text: str) -> str:
        return redact_text(text, self.extra_patterns or None, redact_emails=self.redact_emails)

    def before_llm(self, step: int, messages: list[Message]) -> None:
        for msg in messages:
            if msg.content:
                msg.content = self._clean(msg.content)

    def after_tool(self, step: int, result: ToolResult) -> None:
        if result.output:
            result.output = self._clean(result.output)
