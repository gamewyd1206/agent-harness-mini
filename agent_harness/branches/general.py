"""General-purpose task branch: planning checklists, safe math, and scratchpad."""

from __future__ import annotations

import ast
from datetime import datetime, timezone
import operator
from pathlib import Path
import threading

from ..core.tools import ToolSpec, tool
from ..core.types import RunContext
from .base import BranchPreset


_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_MAX_EXPR_CHARS = 256
_MAX_AST_NODES = 64


def _safe_eval(node: ast.AST, node_counter: list[int]) -> float:
    node_counter[0] += 1
    if node_counter[0] > _MAX_AST_NODES:
        raise ValueError(f"Expression exceeds maximum AST complexity ({_MAX_AST_NODES} nodes).")
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        left = _safe_eval(node.left, node_counter)
        right = _safe_eval(node.right, node_counter)
        if isinstance(node.op, ast.Pow):
            if abs(right) > 1000 or (abs(left) > 1000 and right > 10):
                raise ValueError("Exponent out of safe bounds.")
        return _ALLOWED_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand, node_counter))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def _scope_key(ctx: RunContext | None) -> tuple[str, str]:
    return (ctx.tenant_id, ctx.user_id) if ctx is not None else ("default", "anonymous")


def _build_general_tools(_workspace: Path) -> list[ToolSpec]:
    lock = threading.Lock()
    checklists_by_scope: dict[tuple[str, str], list[dict[str, object]]] = {}
    notes_by_scope: dict[tuple[str, str], dict[str, str]] = {}

    @tool(description="Evaluate a basic arithmetic expression safely (e.g. '(120 + 45) * 0.8').")
    def calculate(expression: str) -> str:
        if len(expression) > _MAX_EXPR_CHARS:
            raise ValueError(f"Expression exceeds maximum length ({_MAX_EXPR_CHARS} chars).")
        tree = ast.parse(expression, mode="eval")
        val = _safe_eval(tree.body, [0])
        return str(int(val) if val.is_integer() else round(val, 6))

    @tool(description="Return the current UTC date and time in ISO-8601 format.")
    def current_time() -> str:
        return datetime.now(timezone.utc).isoformat()

    @tool(description="Create or replace a task checklist from a list of task titles.")
    def set_checklist(items: list[str], ctx: RunContext | None = None) -> list[dict[str, object]]:
        key = _scope_key(ctx)
        with lock:
            checklist = checklists_by_scope.setdefault(key, [])
            checklist.clear()
            for idx, title in enumerate(items, start=1):
                checklist.append({"id": idx, "title": title, "done": False})
            return [dict(item) for item in checklist]

    @tool(description="Mark a checklist item as completed by its 1-based id.")
    def complete_checklist_item(item_id: int, ctx: RunContext | None = None) -> dict[str, object]:
        key = _scope_key(ctx)
        with lock:
            checklist = checklists_by_scope.get(key, [])
            for item in checklist:
                if item["id"] == item_id:
                    item["done"] = True
                    return dict(item)
        raise ValueError(f"Checklist item {item_id} not found.")

    @tool(description="Store or retrieve a short key-value scratchpad note.")
    def scratchpad(key: str, value: str = "", ctx: RunContext | None = None) -> str:
        scope = _scope_key(ctx)
        with lock:
            notes = notes_by_scope.setdefault(scope, {})
            if value:
                notes[key] = value
                return f"Saved note '{key}'."
            return notes.get(key, f"Note '{key}' not found.")

    return [calculate, current_time, set_checklist, complete_checklist_item, scratchpad]


GENERAL_BRANCH = BranchPreset(
    name="general",
    title="General Assistant",
    description="通用任务分支：任务拆解清单、安全计算、时间戳与临时便签。",
    system_prompt=(
        "You are a concise, reliable general-purpose agent. Break complex tasks into clear steps, "
        "use tools when precision is needed, and return direct, actionable answers."
    ),
    build_tools=_build_general_tools,
    default_max_steps=8,
)
