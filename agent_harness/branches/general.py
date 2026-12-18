"""General-purpose task branch: planning checklists, safe math, and scratchpad."""

from __future__ import annotations

import ast
from datetime import datetime, timezone
import operator
from pathlib import Path

from ..core.tools import ToolSpec, tool
from .base import BranchPreset


_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def _build_general_tools(_workspace: Path) -> list[ToolSpec]:
    checklist: list[dict[str, object]] = []
    notes: dict[str, str] = {}

    @tool(description="Evaluate a basic arithmetic expression safely (e.g. '(120 + 45) * 0.8').")
    def calculate(expression: str) -> str:
        tree = ast.parse(expression, mode="eval")
        val = _safe_eval(tree.body)
        return str(int(val) if val.is_integer() else round(val, 6))

    @tool(description="Return the current UTC date and time in ISO-8601 format.")
    def current_time() -> str:
        return datetime.now(timezone.utc).isoformat()

    @tool(description="Create or replace a task checklist from a list of task titles.")
    def set_checklist(items: list[str]) -> list[dict[str, object]]:
        checklist.clear()
        for idx, title in enumerate(items, start=1):
            checklist.append({"id": idx, "title": title, "done": False})
        return checklist

    @tool(description="Mark a checklist item as completed by its 1-based id.")
    def complete_checklist_item(item_id: int) -> dict[str, object]:
        for item in checklist:
            if item["id"] == item_id:
                item["done"] = True
                return item
        raise ValueError(f"Checklist item {item_id} not found.")

    @tool(description="Store or retrieve a short key-value scratchpad note.")
    def scratchpad(key: str, value: str = "") -> str:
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
