"""Core runtime primitives."""

from .context import ContextManager
from .hooks import BaseHook, ConfirmDangerousToolHook, ConsoleLoggerHook, HookDecision, HookManager
from .policy import PolicyHook, PolicyRule, RedactionHook, redact_text
from .runner import AgentRunner
from .schema import extract_json, validate_json_schema
from .session import Session
from .storage import FileSessionStore, FileTraceSink, MemorySessionStore, MemoryTraceSink, SessionStore, TraceSink
from .tools import ToolRegistry, ToolSpec, tool, truncate_output
from .trace import EvalCase, EvalOutcome, TraceRecorder, evaluate_case, format_trace_summary, load_trace
from .types import CancelToken, Event, Message, ModelResponse, PendingApproval, RunContext, RunResult, ToolCall, ToolResult, Usage

__all__ = [
    "AgentRunner",
    "BaseHook",
    "CancelToken",
    "ConfirmDangerousToolHook",
    "ConsoleLoggerHook",
    "ContextManager",
    "EvalCase",
    "EvalOutcome",
    "Event",
    "FileSessionStore",
    "FileTraceSink",
    "HookDecision",
    "HookManager",
    "MemorySessionStore",
    "MemoryTraceSink",
    "Message",
    "ModelResponse",
    "PendingApproval",
    "PolicyHook",
    "PolicyRule",
    "RedactionHook",
    "RunContext",
    "RunResult",
    "Session",
    "SessionStore",
    "ToolCall",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "TraceRecorder",
    "TraceSink",
    "Usage",
    "evaluate_case",
    "extract_json",
    "format_trace_summary",
    "load_trace",
    "redact_text",
    "tool",
    "truncate_output",
    "validate_json_schema",
]
