"""Core runtime primitives."""

from .context import ContextManager
from .hooks import BaseHook, ConfirmDangerousToolHook, ConsoleLoggerHook, HookDecision, HookManager
from .runner import AgentRunner
from .tools import ToolRegistry, ToolSpec, tool
from .trace import EvalCase, EvalOutcome, TraceRecorder, evaluate_case, format_trace_summary, load_trace
from .types import Message, ModelResponse, RunResult, ToolCall, ToolResult, Usage

__all__ = [
    "AgentRunner",
    "BaseHook",
    "ConfirmDangerousToolHook",
    "ConsoleLoggerHook",
    "ContextManager",
    "EvalCase",
    "EvalOutcome",
    "HookDecision",
    "HookManager",
    "Message",
    "ModelResponse",
    "RunResult",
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
]
