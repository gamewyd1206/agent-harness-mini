"""Lightweight tool decorator, JSON Schema inference, and execution registry."""

from __future__ import annotations

import contextvars
from dataclasses import dataclass
import inspect
import json
import threading
import time
from typing import TYPE_CHECKING, Annotated, Any, Callable, Literal, get_args, get_origin, get_type_hints

from .types import RunContext, ToolCall, ToolResult, reset_current_context, set_current_context

if TYPE_CHECKING:
    from .storage import ArtifactStore

_PYTHON_TYPE_TO_JSON: dict[Any, str] = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


def _infer_literal_type(values: list[Any]) -> str:
    if not values:
        return "string"
    if all(isinstance(v, bool) for v in values):
        return "boolean"
    if all(isinstance(v, int) and not isinstance(v, bool) for v in values):
        return "integer"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        return "number"
    return "string"


def _annotation_to_schema(annotation: Any) -> dict[str, Any]:
    if annotation is inspect._empty or annotation is Any:
        return {"type": "string"}
    origin = get_origin(annotation)
    if origin is Annotated:
        args = get_args(annotation)
        schema = _annotation_to_schema(args[0]) if args else {"type": "string"}
        if desc := next((m for m in args[1:] if isinstance(m, str) and m.strip()), None):
            schema["description"] = desc.strip()
        return schema
    if origin is Literal:
        vals = list(get_args(annotation))
        return {"type": _infer_literal_type(vals), "enum": vals}
    if origin is list:
        args = get_args(annotation)
        return {"type": "array", "items": _annotation_to_schema(args[0]) if args else {"type": "string"}}
    if origin is dict:
        return {"type": "object"}
    if origin is not None:
        if non_none := [a for a in get_args(annotation) if a is not type(None)]:
            return _annotation_to_schema(non_none[0])
    return {"type": _PYTHON_TYPE_TO_JSON.get(annotation, "string")}


def truncate_output(text: str, max_chars: int) -> str:
    """Smart head+tail truncation keeping the beginning and end of large tool outputs."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    if max_chars < 80:
        return text[:max_chars]
    marker_len = len(f"\n... [truncated {len(text) - max_chars} chars] ...\n") + 4
    usable = max(20, max_chars - marker_len)
    head_len = int(usable * 0.7)
    tail_len = usable - head_len
    marker = f"\n... [truncated {len(text) - head_len - tail_len} chars] ...\n"
    return text[:head_len] + marker + (text[-tail_len:] if tail_len > 0 else "")


def _is_run_context_annotation(annotation: Any) -> bool:
    if annotation is RunContext:
        return True
    if isinstance(annotation, str):
        return annotation.replace(" ", "") in {"RunContext", "RunContext|None", "Optional[RunContext]"}
    origin = get_origin(annotation)
    if origin is Annotated:
        args = get_args(annotation)
        return bool(args) and _is_run_context_annotation(args[0])
    if origin is not None:
        non_none = [a for a in get_args(annotation) if a is not type(None)]
        return len(non_none) == 1 and _is_run_context_annotation(non_none[0])
    return False


def _context_param_name(func: Callable[..., Any]) -> str | None:
    try:
        hints = get_type_hints(func, include_extras=True)
    except Exception:
        hints = {}
    for name, param in inspect.signature(func).parameters.items():
        if _is_run_context_annotation(hints.get(name, param.annotation)):
            return name
    return None


def _validate_arguments(func: Callable[..., Any], args: dict[str, Any], *, skip_params: set[str] | None = None) -> str | None:
    sig = inspect.signature(func)
    skipped = skip_params or set()
    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        if unexpected := [k for k in args if k not in sig.parameters or k in skipped]:
            return f"unexpected argument(s): {', '.join(unexpected)}"
    req_kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    missing = [n for n, p in sig.parameters.items() if n not in skipped and p.kind in req_kinds and p.default is inspect._empty and n not in args]
    return f"missing required argument(s): {', '.join(missing)}" if missing else None


def build_tool_schema(func: Callable[..., Any]) -> dict[str, Any]:
    try:
        hints = get_type_hints(func, include_extras=True)
    except Exception:
        hints = {}
    ctx_param = _context_param_name(func)
    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, param in inspect.signature(func).parameters.items():
        if name == ctx_param:
            continue
        prop = _annotation_to_schema(hints.get(name, param.annotation))
        if param.default is not inspect._empty and param.default is not None:
            prop["default"] = param.default
        elif param.default is inspect._empty:
            required.append(name)
        properties[name] = prop
    return {"type": "object", "properties": properties, "required": required}


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., Any]
    dangerous: bool = False
    timeout_s: float = 15.0
    idempotent: bool = False

    def to_openai_schema(self) -> dict[str, Any]:
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}

    def to_anthropic_schema(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "input_schema": self.parameters}

    def to_gemini_schema(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


def tool(
    name: str | None = None,
    description: str | None = None,
    *,
    dangerous: bool = False,
    timeout_s: float = 15.0,
    idempotent: bool = False,
) -> Callable[[Callable[..., Any]], ToolSpec]:
    def decorator(func: Callable[..., Any]) -> ToolSpec:
        tool_name = name or func.__name__
        doc = (description or inspect.getdoc(func) or f"Execute tool {tool_name}").strip()
        return ToolSpec(name=tool_name, description=doc, parameters=build_tool_schema(func), func=func, dangerous=dangerous, timeout_s=timeout_s, idempotent=idempotent)

    return decorator


class ToolRegistry:
    """Stores and executes tools with validation, non-blocking timeout, dry-run, artifact offloading, and contextvars isolation."""

    def __init__(self, tools: list[ToolSpec] | None = None, *, max_output_chars: int = 12000, artifact_store: ArtifactStore | None = None) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self.max_output_chars = max_output_chars
        self.artifact_store = artifact_store
        for spec in tools or ():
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

    @staticmethod
    def _err_result(call: ToolCall, msg: str, start: float) -> ToolResult:
        return ToolResult(tool_call_id=call.id, name=call.name, output=msg, ok=False, duration_ms=(time.perf_counter() - start) * 1000.0)

    def execute(self, call: ToolCall, *, context: RunContext | None = None, dry_run: bool = False) -> ToolResult:
        start = time.perf_counter()
        if (spec := self._tools.get(call.name)) is None:
            return self._err_result(call, f"Error: Unknown tool '{call.name}'. Available tools: {', '.join(self.names())}", start)
        if not isinstance(call.arguments, dict):
            return self._err_result(call, f"Error: Invalid arguments for '{call.name}': expected JSON object.", start)

        ctx_param = _context_param_name(spec.func)
        if (verr := _validate_arguments(spec.func, call.arguments, skip_params={ctx_param} if ctx_param else None)) is not None:
            return self._err_result(call, f"Error: Invalid arguments for '{call.name}': {verr}", start)
        if dry_run and spec.dangerous:
            return ToolResult(tool_call_id=call.id, name=call.name, output=f"[DRY RUN] Would execute '{call.name}' with args: {json.dumps(call.arguments, ensure_ascii=False)}", ok=True, duration_ms=(time.perf_counter() - start) * 1000.0)

        call_kwargs = dict(call.arguments)
        if ctx_param is not None:
            call_kwargs[ctx_param] = context or RunContext()

        result_box: list[Any] = []
        error_box: list[BaseException] = []

        def _worker() -> None:
            tok = set_current_context(context) if context is not None else None
            try:
                result_box.append(spec.func(**call_kwargs))
            except BaseException as exc:  # noqa: BLE001
                error_box.append(exc)
            finally:
                if tok is not None:
                    reset_current_context(tok)

        worker = threading.Thread(target=contextvars.copy_context().run, args=(_worker,), daemon=True)
        worker.start()
        worker.join(timeout=spec.timeout_s)
        if worker.is_alive():
            return self._err_result(call, f"Error: Tool '{call.name}' timed out after {spec.timeout_s}s.", start)
        if error_box:
            exc = error_box[0]
            return self._err_result(call, f"Error executing '{call.name}': {type(exc).__name__}: {exc}", start)

        raw_out = result_box[0] if result_box else ""
        text_out = json.dumps(raw_out, ensure_ascii=False, indent=2) if isinstance(raw_out, (dict, list)) else str(raw_out)
        if self.max_output_chars > 0 and len(text_out) > self.max_output_chars:
            truncated = truncate_output(text_out, self.max_output_chars)
            if self.artifact_store is not None:
                art_id = self.artifact_store.put(call.name, text_out, tenant_id=context.tenant_id if context else "default")
                text_out = f"{truncated}\n[full output stored as artifact: {art_id}]"
            else:
                text_out = truncated
        return ToolResult(tool_call_id=call.id, name=call.name, output=text_out, ok=True, duration_ms=(time.perf_counter() - start) * 1000.0)
