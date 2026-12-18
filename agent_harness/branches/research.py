"""Research branch: structured source notebook, citation tracking, and brief export."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

from ..core.session import atomic_write_text
from ..core.tools import ToolSpec, tool
from ..core.types import RunContext
from .base import BranchPreset


def _scope_key(ctx: RunContext | None) -> tuple[str, str]:
    return (ctx.tenant_id, ctx.user_id) if ctx is not None else ("default", "anonymous")


def _build_research_tools(workspace: Path) -> list[ToolSpec]:
    base = workspace.resolve()
    lock = threading.Lock()
    sources_by_scope: dict[tuple[str, str], dict[str, dict[str, str]]] = {}

    @tool(description="Record a research source note with an ID, title, finding, and optional URL.")
    def add_source_note(source_id: str, title: str, finding: str, url: str = "", ctx: RunContext | None = None) -> dict[str, Any]:
        key = _scope_key(ctx)
        with lock:
            sources = sources_by_scope.setdefault(key, {})
            sources[source_id] = {"id": source_id, "title": title, "finding": finding, "url": url}
            return {"stored": dict(sources[source_id]), "total_sources": len(sources)}

    @tool(description="List all collected research source notes.")
    def list_sources(ctx: RunContext | None = None) -> list[dict[str, str]]:
        key = _scope_key(ctx)
        with lock:
            return [dict(item) for item in sources_by_scope.get(key, {}).values()]

    @tool(description="Export a Markdown research brief with references into the workspace.", dangerous=True)
    def export_research_brief(filename: str, title: str, synthesis: str, ctx: RunContext | None = None) -> str:
        target = (base / filename).resolve()
        try:
            target.relative_to(base)
        except ValueError as exc:
            raise PermissionError(f"Path escapes workspace: {filename}") from exc

        key = _scope_key(ctx)
        with lock:
            items = [dict(item) for item in sources_by_scope.get(key, {}).values()]

        lines = [f"# {title}", "", synthesis.strip(), "", "## References"]
        for item in items:
            ref = f"- [{item['id']}] **{item['title']}**: {item['finding']}"
            if item["url"]:
                ref += f" ({item['url']})"
            lines.append(ref)
        atomic_write_text(target, "\n".join(lines) + "\n")
        return f"Exported research brief to {filename}"

    return [add_source_note, list_sources, export_research_brief]


RESEARCH_BRANCH = BranchPreset(
    name="research",
    title="Research & Synthesis Agent",
    description="研究分支：资料来源卡片记录、证据归集与带引用列表的 Markdown 简报导出。",
    system_prompt=(
        "You are a rigorous research analyst. Track every claim to a source note, highlight gaps or "
        "conflicts explicitly, and synthesize clear evidence-backed briefs."
    ),
    build_tools=_build_research_tools,
    default_max_steps=12,
)
