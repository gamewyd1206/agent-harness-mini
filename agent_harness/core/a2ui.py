"""Zero-dependency A2UI (Agent-to-User Interface) v0.8 / v0.9 declarative UI protocol adapter."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable

from .delivery import DeliveryReceipt, _safe_placeholder
from .goal import GoalState
from .session import atomic_write_text
from .types import PendingApproval, RunResult

A2UI_STANDARD_CATALOG_V08 = "https://a2ui.org/specification/v0_8/standard_catalog_definition.json"
A2UI_STANDARD_CATALOG_V09 = "https://a2ui.org/specification/v0_9/standard_catalog_definition.json"

DEFAULT_A2UI_COMPONENTS = frozenset(
    {"Column", "Row", "Card", "Text", "Button", "TextField", "CheckBox", "Badge", "List", "Divider", "Icon", "Image"}
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_version(protocol_version: str) -> str:
    ver = str(protocol_version).strip().lstrip("v")
    if ver.startswith("0.9"):
        return "0.9"
    return "0.8"


@dataclass
class A2UIComponent:
    """Single declarative UI component belonging to a trusted A2UI catalog."""

    id: str
    component_type: str
    props: dict[str, Any] = field(default_factory=dict)

    def to_v08_dict(self) -> dict[str, Any]:
        return {"id": self.id, "component": {self.component_type: dict(self.props)}}

    def to_v09_dict(self) -> dict[str, Any]:
        return {"id": self.id, "component": self.component_type, **dict(self.props)}


@dataclass
class A2UIUserAction:
    """Client -> Agent interaction payload emitted when a user triggers an A2UI action."""

    name: str
    surface_id: str
    source_component_id: str = ""
    context: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "userAction": {
                "name": self.name,
                "surfaceId": self.surface_id,
                "sourceComponentId": self.source_component_id,
                "timestamp": self.timestamp,
                "context": dict(self.context),
            }
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "A2UIUserAction":
        raw = data.get("userAction") if isinstance(data.get("userAction"), dict) else data
        if not isinstance(raw, dict):
            raise ValueError("A2UIUserAction payload must be an object.")
        name = str(raw.get("name") or "").strip()
        surface_id = str(raw.get("surfaceId") or raw.get("surface_id") or "").strip()
        if not name:
            raise ValueError("A2UIUserAction requires non-empty 'name'.")
        return cls(
            name=name,
            surface_id=surface_id or "default",
            source_component_id=str(raw.get("sourceComponentId") or raw.get("source_component_id") or ""),
            context=dict(raw.get("context") or {}),
            timestamp=str(raw.get("timestamp") or _utc_now()),
        )


def _to_v08_value_entry(key: str, val: Any) -> dict[str, Any]:
    if isinstance(val, bool):
        return {"key": key, "valueBoolean": val}
    if isinstance(val, (int, float)):
        return {"key": key, "valueNumber": val}
    if isinstance(val, dict):
        return {"key": key, "valueMap": [_to_v08_value_entry(str(k), v) for k, v in val.items()]}
    return {"key": key, "valueString": json.dumps(val, ensure_ascii=False) if isinstance(val, list) else str(val)}


class A2UISurfaceBuilder:
    """Fluent builder producing A2UI v0.8 or v0.9 JSON messages for a Surface."""

    def __init__(
        self,
        surface_id: str,
        *,
        catalog_id: str | None = None,
        protocol_version: str = "0.8",
    ) -> None:
        self.surface_id = surface_id
        self.protocol_version = _normalize_version(protocol_version)
        self.catalog_id = catalog_id or (
            A2UI_STANDARD_CATALOG_V09 if self.protocol_version == "0.9" else A2UI_STANDARD_CATALOG_V08
        )
        self._components: list[A2UIComponent] = []
        self._data: dict[str, Any] = {}

    def add_component(self, comp_id: str, component_type: str, **props: Any) -> "A2UISurfaceBuilder":
        self._components.append(A2UIComponent(id=comp_id, component_type=component_type, props=props))
        return self

    def text(self, comp_id: str, text_value: str, *, usage_hint: str = "body") -> "A2UISurfaceBuilder":
        val = text_value if self.protocol_version == "0.9" else {"literalString": text_value}
        props: dict[str, Any] = {"text": val}
        if self.protocol_version == "0.9":
            props["variant"] = usage_hint
        else:
            props["usageHint"] = usage_hint
        return self.add_component(comp_id, "Text", **props)

    def button(
        self,
        comp_id: str,
        label_id: str,
        action_name: str,
        *,
        context: dict[str, Any] | None = None,
        primary: bool = False,
    ) -> "A2UISurfaceBuilder":
        ctx_items: Any
        if self.protocol_version == "0.9":
            ctx_items = dict(context or {})
        else:
            ctx_items = [
                {"key": k, "value": {"literalString": v} if isinstance(v, str) else {"literalNumber": v} if isinstance(v, (int, float)) and not isinstance(v, bool) else {"literalBoolean": bool(v)}}
                for k, v in (context or {}).items()
            ]
        props: dict[str, Any] = {
            "child": label_id,
            "action": {"name": action_name, "context": ctx_items},
        }
        if primary:
            props["primary"] = True
        return self.add_component(comp_id, "Button", **props)

    def card(self, comp_id: str, child_id: str) -> "A2UISurfaceBuilder":
        return self.add_component(comp_id, "Card", child=child_id)

    def column(self, comp_id: str, children: list[str]) -> "A2UISurfaceBuilder":
        payload = list(children) if self.protocol_version == "0.9" else {"explicitList": list(children)}
        return self.add_component(comp_id, "Column", children=payload)

    def row(self, comp_id: str, children: list[str]) -> "A2UISurfaceBuilder":
        payload = list(children) if self.protocol_version == "0.9" else {"explicitList": list(children)}
        return self.add_component(comp_id, "Row", children=payload)

    def text_field(self, comp_id: str, label: str, value_path: str) -> "A2UISurfaceBuilder":
        if self.protocol_version == "0.9":
            return self.add_component(comp_id, "TextField", label=label, value={"path": value_path})
        return self.add_component(comp_id, "TextField", label={"literalString": label}, text={"path": value_path})

    def set_data(self, path: str, value: Any) -> "A2UISurfaceBuilder":
        key = path.lstrip("/") or "value"
        self._data[key] = value
        return self

    def build_messages(self, root_id: str) -> list[dict[str, Any]]:
        if self.protocol_version == "0.9":
            msgs: list[dict[str, Any]] = [
                {
                    "version": "v0.9",
                    "createSurface": {"surfaceId": self.surface_id, "catalogId": self.catalog_id},
                },
                {
                    "version": "v0.9",
                    "updateComponents": {
                        "surfaceId": self.surface_id,
                        "components": [c.to_v09_dict() for c in self._components],
                    },
                },
            ]
            if self._data:
                msgs.append(
                    {
                        "version": "v0.9",
                        "updateDataModel": {"surfaceId": self.surface_id, "path": "/", "value": dict(self._data)},
                    }
                )
            return msgs

        msgs = [
            {
                "surfaceUpdate": {
                    "surfaceId": self.surface_id,
                    "components": [c.to_v08_dict() for c in self._components],
                }
            }
        ]
        if self._data:
            msgs.append(
                {
                    "dataModelUpdate": {
                        "surfaceId": self.surface_id,
                        "contents": [_to_v08_value_entry(k, v) for k, v in self._data.items()],
                    }
                }
            )
        msgs.append(
            {
                "beginRendering": {
                    "surfaceId": self.surface_id,
                    "root": root_id,
                    "catalogId": self.catalog_id,
                }
            }
        )
        return msgs


def delete_surface_message(surface_id: str, *, protocol_version: str = "0.8") -> dict[str, Any]:
    if _normalize_version(protocol_version) == "0.9":
        return {"version": "v0.9", "deleteSurface": {"surfaceId": surface_id}}
    return {"deleteSurface": {"surfaceId": surface_id}}


def a2ui_to_jsonl(messages: list[dict[str, Any]]) -> str:
    return "\n".join(json.dumps(m, ensure_ascii=False) for m in messages) + ("\n" if messages else "")


def validate_a2ui_messages(
    messages: list[dict[str, Any]],
    *,
    allowed_components: set[str] | frozenset[str] | None = None,
) -> list[str]:
    """Validate A2UI envelope keys and enforce trusted component catalog allowlist."""
    allow = set(allowed_components or DEFAULT_A2UI_COMPONENTS)
    known_keys = {
        "surfaceUpdate",
        "dataModelUpdate",
        "beginRendering",
        "deleteSurface",
        "createSurface",
        "updateComponents",
        "updateDataModel",
    }
    errors: list[str] = []
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            errors.append(f"message[{idx}]: expected object")
            continue
        payload_keys = [k for k in msg if k != "version"]
        if len(payload_keys) != 1 or payload_keys[0] not in known_keys:
            errors.append(f"message[{idx}]: invalid A2UI message envelope keys {payload_keys!r}")
            continue
        key = payload_keys[0]
        if key in {"surfaceUpdate", "updateComponents"}:
            comps = (msg[key] or {}).get("components") or []
            for comp in comps:
                raw_comp = comp.get("component")
                if isinstance(raw_comp, dict):
                    types = list(raw_comp.keys())
                elif isinstance(raw_comp, str):
                    types = [raw_comp]
                else:
                    errors.append(f"message[{idx}]: invalid component definition in {comp!r}")
                    continue
                for ctype in types:
                    if ctype not in allow:
                        errors.append(f"message[{idx}]: untrusted component '{ctype}' not in catalog")
    return errors


def render_approval_surface(
    pending: PendingApproval,
    *,
    session_id: str,
    surface_id: str | None = None,
    protocol_version: str = "0.8",
) -> list[dict[str, Any]]:
    """Build an interactive A2UI approval card for a paused dangerous tool call."""
    call = pending.tool_calls[pending.call_index]
    sid = surface_id or f"approval_{session_id}"
    b = A2UISurfaceBuilder(sid, protocol_version=protocol_version)
    args_preview = json.dumps(call.arguments, ensure_ascii=False)[:300]
    b.text("title", f"Approval Required: {call.name}", usage_hint="h3")
    b.text("reason", pending.reason or "Human confirmation required before execution.")
    b.text("args", f"Arguments: {args_preview}", usage_hint="caption")
    b.text("approve_lbl", "Approve")
    b.text("reject_lbl", "Reject")
    b.button(
        "approve_btn",
        "approve_lbl",
        "approve",
        context={"session_id": session_id, "call_index": pending.call_index, "tool": call.name},
        primary=True,
    )
    b.button(
        "reject_btn",
        "reject_lbl",
        "reject",
        context={"session_id": session_id, "call_index": pending.call_index, "tool": call.name},
    )
    b.row("actions", ["approve_btn", "reject_btn"])
    b.column("layout", ["title", "reason", "args", "actions"])
    b.card("root", "layout")
    b.set_data("session_id", session_id)
    b.set_data("tool", call.name)
    return b.build_messages("root")


def render_result_surface(
    result: RunResult,
    *,
    session_id: str = "",
    surface_id: str | None = None,
    protocol_version: str = "0.8",
) -> list[dict[str, Any]]:
    """Build an A2UI surface representing a RunResult (or HITL approval card if paused)."""
    if result.pending_approval is not None and session_id:
        return render_approval_surface(
            result.pending_approval,
            session_id=session_id,
            surface_id=surface_id,
            protocol_version=protocol_version,
        )
    sid = surface_id or f"run_{result.run_id}"
    b = A2UISurfaceBuilder(sid, protocol_version=protocol_version)
    b.text("title", f"Run {result.run_id} ({result.branch})", usage_hint="h3")
    b.text(
        "meta",
        f"Status: {result.stopped_reason} | Steps: {result.steps} | Tokens: {result.usage.total_tokens} | Cost: ${result.cost_usd:.6f}",
        usage_hint="caption",
    )
    b.text("body", result.final_output[:3000] or "(empty)")
    children = ["title", "meta", "body"]
    if result.parsed_output is not None:
        b.text("structured", json.dumps(result.parsed_output, ensure_ascii=False, indent=2)[:1500], usage_hint="caption")
        children.append("structured")
    b.column("layout", children)
    b.card("root", "layout")
    b.set_data("run_id", result.run_id)
    b.set_data("stopped_reason", result.stopped_reason)
    return b.build_messages("root")


def render_goal_surface(
    state: GoalState,
    *,
    surface_id: str | None = None,
    protocol_version: str = "0.8",
) -> list[dict[str, Any]]:
    """Build an A2UI progress & control card for an unattended GoalRunner GoalState."""
    sid = surface_id or f"goal_{state.goal_id}"
    b = A2UISurfaceBuilder(sid, protocol_version=protocol_version)
    max_cycles = state.spec.max_cycles if state.spec else state.cycles_completed
    b.text("title", f"Goal {state.goal_id} [{state.status}]", usage_hint="h3")
    b.text("objective", f"Objective: {state.objective[:500]}")
    b.text(
        "metrics",
        f"Cycles: {state.cycles_completed}/{max_cycles} | Steps: {state.total_steps} | "
        f"Tokens: {state.total_tokens} | Cost: ${state.total_cost_usd:.6f}",
        usage_hint="caption",
    )
    b.text("verifier", f"Verifier: {state.last_verifier_detail[:500] or '-'}", usage_hint="caption")
    children = ["title", "objective", "metrics", "verifier"]
    if state.status == "running":
        b.text("cancel_lbl", "Cancel Goal")
        b.button("cancel_btn", "cancel_lbl", "cancel_goal", context={"goal_id": state.goal_id})
        children.append("cancel_btn")
    elif state.status in {"waiting_approval", "cancelled", "stalled", "timeout", "max_cycles"}:
        b.text("resume_lbl", "Resume Goal")
        b.button("resume_btn", "resume_lbl", "resume_goal", context={"goal_id": state.goal_id}, primary=True)
        children.append("resume_btn")
    b.column("layout", children)
    b.card("root", "layout")
    b.set_data("goal_id", state.goal_id)
    b.set_data("status", state.status)
    return b.build_messages("root")


class A2UIOutputSink:
    """OutputSink rendering RunResult into A2UI JSONL files and/or callback delivery."""

    def __init__(
        self,
        path_template: str | Path | None = None,
        *,
        protocol_version: str = "0.8",
        on_messages: Callable[[RunResult, list[dict[str, Any]]], Any] | None = None,
        name: str = "a2ui",
    ) -> None:
        self.path_template = str(path_template) if path_template is not None else None
        self.protocol_version = _normalize_version(protocol_version)
        self.on_messages = on_messages
        self.name = name

    def deliver(self, result: RunResult) -> DeliveryReceipt:
        messages = render_result_surface(result, protocol_version=self.protocol_version)
        target = self.name
        if self.path_template is not None:
            ctx = result.context
            mapping = {
                "tenant_id": _safe_placeholder(ctx.tenant_id if ctx else "default"),
                "user_id": _safe_placeholder(ctx.user_id if ctx else "anonymous"),
                "branch": _safe_placeholder(result.branch),
                "run_id": _safe_placeholder(result.run_id),
                "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            }
            path = Path(self.path_template.format(**mapping))
            atomic_write_text(path, a2ui_to_jsonl(messages))
            target = str(path)
        if self.on_messages is not None:
            self.on_messages(result, messages)
        return DeliveryReceipt(sink_name=self.name, ok=True, target=target, detail=f"rendered {len(messages)} a2ui msgs")
