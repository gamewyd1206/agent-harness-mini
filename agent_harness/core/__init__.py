"""Core runtime primitives."""

from .context import ContextManager
from .hooks import BaseHook, ConfirmDangerousToolHook, ConsoleLoggerHook, HookDecision, HookManager
from .runner import AgentRunner
from .session import Session
from .tools import ToolRegistry, ToolSpec, tool, truncate_output
from .trace import EvalCase, EvalOutcome, TraceRecorder, evaluate_case, format_trace_summary, load_trace
from .types import Event, Message, ModelResponse, RunResult, ToolCall, ToolResult, Usage

__all__ = [
    "AgentRunner",
    "BaseHook",
    "ConfirmDangerousToolHook",
    "ConsoleLoggerHook",
    "ContextManager",
    "EvalCase",
    "EvalOutcome",
    "Event",
    "HookDecision",
    "HookManager",
    "Message",
    "ModelResponse",
    "RunResult",
    "Session",
    "ToolCall",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "TraceRecorder",
    "Usage",
    "evaluate_case",
    "format_trace_summary",
    "load_trace",
    "tool",
    "truncate_output",
]
