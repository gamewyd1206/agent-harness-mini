"""Lightweight tool decorator, JSON Schema inference, and execution registry."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
import inspect
import json
import time
from typing import Any, Callable, get_args, get_origin, get_type_hints

from .types import ToolCall, ToolResult


_PYTHON_TYPE_TO_JSON: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _annotation_to_schema(annotation: Any) -> dict[str, Any]:
    if annotation is inspect._empty or annotation is Any:
        return {"type": "string"}
    origin = get_origin(annotation)
    if origin is list:
        args = get_args(annotation)
        item_schema = _annotation_to_schema(args[0]) if args else {"type": "string"}
        return {"type": "array", "items": item_schema}
    if origin is dict:
        return {"type": "object"}
    if origin is not None:
        # Handle Optional[T] / Union[T, None]
        non_none = [a for a in get_args(annotation) if a is not type(None)]
        if non_none:
            return _annotation_to_schema(non_none[0])
    json_type = _PYTHON_TYPE_TO_JSON.get(annotation, "string")
    return {"type": json_type}


def build_tool_schema(func: Callable[..., Any]) -> dict[str, Any]:
    sig = inspect.signature(func)
    try:
        hints = get_type_hints(func)
    except Exception:
        hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []

    for param_name, param in sig.parameters.items():
        ann = hints.get(param_name, param.annotation)
        prop = _annotation_to_schema(ann)
        if param.default is not inspect._empty and param.default is not None:
            prop["default"] = param.default
        else:
            if param.default is inspect._empty:
                required.append(param_name)
        properties[param_name] = prop

    return {
        "type": "object",
        "properties": properties,
        "required": required,
    }


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., Any]
    dangerous: bool = False
    timeout_s: float = 15.0

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def to_anthropic_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters,
        }

    def to_gemini_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


def tool(
    name: str | None = None,
    description: str | None = None,
    *,
    dangerous: bool = False,
    timeout_s: float = 15.0,
) -> Callable[[Callable[..., Any]], ToolSpec]:
    """Decorator to turn a plain Python function into a ToolSpec."""

    def decorator(func: Callable[..., Any]) -> ToolSpec:
        tool_name = name or func.__name__
        doc = (description or inspect.getdoc(func) or f"Execute tool {tool_name}").strip()
        schema = build_tool_schema(func)
        return ToolSpec(
            name=tool_name,
            description=doc,
            parameters=schema,
            func=func,
            dangerous=dangerous,
            timeout_s=timeout_s,
        )

    return decorator


class ToolRegistry:
    """Stores and executes tools with timeout & exception isolation."""

    def __init__(self, tools: list[ToolSpec] | None = None) -> None:
        self._tools: dict[str, ToolSpec] = {}
        if tools:
            for spec in tools:
                self.register(spec)

    def register(self, spec: ToolSpec | Callable[..., Any]) -> ToolSpec:
        if not isinstance(spec, ToolSpec):
            spec = tool()(spec)
        self._tools[spec.name] = spec
        return spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def list_specs(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def execute(self, call: ToolCall) -> ToolResult:
        start = time.perf_counter()
        spec = self._tools.get(call.name)
        if spec is None:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                output=f"Error: Unknown tool '{call.name}'. Available tools: {', '.join(self.names())}",
                ok=False,
                duration_ms=(time.perf_counter() - start) * 1000.0,
            )

        args = call.arguments if isinstance(call.arguments, dict) else {}

        def _invoke() -> Any:
            return spec.func(**args)

        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(_invoke)
                raw_out = future.result(timeout=spec.timeout_s)
            if isinstance(raw_out, (dict, list)):
                text_out = json.dumps(raw_out, ensure_ascii=False, indent=2)
            else:
                text_out = str(raw_out)
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                output=text_out,
                ok=True,
                duration_ms=(time.perf_counter() - start) * 1000.0,
            )
        except FuturesTimeoutError:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                output=f"Error: Tool '{call.name}' timed out after {spec.timeout_s}s.",
                ok=False,
                duration_ms=(time.perf_counter() - start) * 1000.0,
            )
        except Exception as exc:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                output=f"Error executing '{call.name}': {type(exc).__name__}: {exc}",
                ok=False,
                duration_ms=(time.perf_counter() - start) * 1000.0,
            )
