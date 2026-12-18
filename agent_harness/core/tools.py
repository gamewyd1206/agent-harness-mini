"""Lightweight tool decorator, JSON Schema inference, and execution registry."""

from __future__ import annotations

from dataclasses import dataclass
import contextvars
import inspect
import json
import threading
import time
from typing import TYPE_CHECKING, Annotated, Any, Callable, Literal, get_args, get_origin, get_type_hints

from .types import RunContext, ToolCall, ToolResult, reset_current_context, set_current_context

if TYPE_CHECKING:
    from .storage import ArtifactStore


_PYTHON_TYPE_TO_JSON: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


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
        desc = next((meta for meta in args[1:] if isinstance(meta, str) and meta.strip()), None)
        if desc:
            schema["description"] = desc.strip()
        return schema
    if origin is Literal:
        values = list(get_args(annotation))
        return {"type": _infer_literal_type(values), "enum": values}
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


def truncate_output(text: str, max_chars: int) -> str:
    """Smart head+tail truncation keeping the beginning and end of large tool outputs."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    if max_chars < 80:
        return text[:max_chars]

    # Reserve up to ~48 chars for marker so final output stays within max_chars
    approx_dropped = len(text) - max_chars
    marker_len = len(f"\n... [truncated {approx_dropped} chars] ...\n") + 4
    usable = max(20, max_chars - marker_len)
    head_len = int(usable * 0.7)
    tail_len = usable - head_len
    dropped = len(text) - head_len - tail_len
    marker = f"\n... [truncated {dropped} chars] ...\n"
    return text[:head_len] + marker + (text[-tail_len:] if tail_len > 0 else "")


def _is_run_context_annotation(annotation: Any) -> bool:
    if annotation is RunContext:
        return True
    if isinstance(annotation, str):
        cleaned = annotation.replace(" ", "")
        return cleaned in {"RunContext", "RunContext|None", "Optional[RunContext]"}
    origin = get_origin(annotation)
    if origin is Annotated:
        args = get_args(annotation)
        return bool(args) and _is_run_context_annotation(args[0])
    if origin is not None:
        non_none = [a for a in get_args(annotation) if a is not type(None)]
        return len(non_none) == 1 and _is_run_context_annotation(non_none[0])
    return False


def _context_param_name(func: Callable[..., Any]) -> str | None:
    sig = inspect.signature(func)
    try:
        hints = get_type_hints(func, include_extras=True)
    except Exception:
        hints = {}
    for param_name, param in sig.parameters.items():
        ann = hints.get(param_name, param.annotation)
        if _is_run_context_annotation(ann):
            return param_name
    return None


def _validate_arguments(
    func: Callable[..., Any],
    args: dict[str, Any],
    *,
    skip_params: set[str] | None = None,
) -> str | None:
    sig = inspect.signature(func)
    skipped = skip_params or set()
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if not accepts_kwargs:
        unexpected = [k for k in args if k not in sig.parameters or k in skipped]
        if unexpected:
            return f"unexpected argument(s): {', '.join(unexpected)}"

    missing = [
        name
        for name, param in sig.parameters.items()
        if name not in skipped
        and param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        and param.default is inspect._empty
        and name not in args
    ]
    if missing:
        return f"missing required argument(s): {', '.join(missing)}"
    return None


def build_tool_schema(func: Callable[..., Any]) -> dict[str, Any]:
    sig = inspect.signature(func)
    try:
        hints = get_type_hints(func, include_extras=True)
    except Exception:
        hints = {}

    ctx_param = _context_param_name(func)
    properties: dict[str, Any] = {}
    required: list[str] = []

    for param_name, param in sig.parameters.items():
        if param_name == ctx_param:
            continue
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
    idempotent: bool = False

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
    idempotent: bool = False,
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
            idempotent=idempotent,
        )

    return decorator


class ToolRegistry:
    """Stores and executes tools with validation, non-blocking timeout, dry-run, artifact offloading, and isolation."""

    def __init__(
        self,
        tools: list[ToolSpec] | None = None,
        *,
        max_output_chars: int = 12000,
        artifact_store: ArtifactStore | None = None,
    ) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self.max_output_chars = max_output_chars
        self.artifact_store = artifact_store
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

    def execute(
        self,
        call: ToolCall,
        *,
        context: RunContext | None = None,
        dry_run: bool = False,
    ) -> ToolResult:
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

        if not isinstance(call.arguments, dict):
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                output=f"Error: Invalid arguments for '{call.name}': expected JSON object.",
                ok=False,
                duration_ms=(time.perf_counter() - start) * 1000.0,
            )

        args = call.arguments
        ctx_param = _context_param_name(spec.func)
        skip_params = {ctx_param} if ctx_param else None
        validation_err = _validate_arguments(spec.func, args, skip_params=skip_params)
        if validation_err is not None:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                output=f"Error: Invalid arguments for '{call.name}': {validation_err}",
                ok=False,
                duration_ms=(time.perf_counter() - start) * 1000.0,
            )

        if dry_run and spec.dangerous:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                output=f"[DRY RUN] Would execute '{call.name}' with args: {json.dumps(args, ensure_ascii=False)}",
                ok=True,
                duration_ms=(time.perf_counter() - start) * 1000.0,
            )

        call_kwargs = dict(args)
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

        ctx_snapshot = contextvars.copy_context()
        worker = threading.Thread(target=ctx_snapshot.run, args=(_worker,), daemon=True)
        worker.start()
        worker.join(timeout=spec.timeout_s)

        if worker.is_alive():
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                output=f"Error: Tool '{call.name}' timed out after {spec.timeout_s}s.",
                ok=False,
                duration_ms=(time.perf_counter() - start) * 1000.0,
            )

        if error_box:
            exc = error_box[0]
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                output=f"Error executing '{call.name}': {type(exc).__name__}: {exc}",
                ok=False,
                duration_ms=(time.perf_counter() - start) * 1000.0,
            )

        raw_out = result_box[0] if result_box else ""
        text_out = json.dumps(raw_out, ensure_ascii=False, indent=2) if isinstance(raw_out, (dict, list)) else str(raw_out)
        if self.max_output_chars > 0 and len(text_out) > self.max_output_chars:
            truncated = truncate_output(text_out, self.max_output_chars)
            if self.artifact_store is not None:
                tenant = context.tenant_id if context else "default"
                artifact_id = self.artifact_store.put(call.name, text_out, tenant_id=tenant)
                text_out = f"{truncated}\n[full output stored as artifact: {artifact_id}]"
            else:
                text_out = truncated
        return ToolResult(
            tool_call_id=call.id,
            name=call.name,
            output=text_out,
            ok=True,
            duration_ms=(time.perf_counter() - start) * 1000.0,
        )
