"""Research branch: structured source notebook, citation tracking, and brief export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.tools import ToolSpec, tool
from .base import BranchPreset


def _build_research_tools(workspace: Path) -> list[ToolSpec]:
    sources: dict[str, dict[str, str]] = {}

    @tool(description="Record a research source note with an ID, title, finding, and optional URL.")
    def add_source_note(source_id: str, title: str, finding: str, url: str = "") -> dict[str, Any]:
        sources[source_id] = {"id": source_id, "title": title, "finding": finding, "url": url}
        return {"stored": sources[source_id], "total_sources": len(sources)}

    @tool(description="List all collected research source notes.")
    def list_sources() -> list[dict[str, str]]:
        return list(sources.values())

    @tool(description="Export a Markdown research brief with references into the workspace.")
    def export_research_brief(filename: str, title: str, synthesis: str) -> str:
        target = (workspace / filename).resolve()
        target.relative_to(workspace)
        lines = [f"# {title}", "", synthesis.strip(), "", "## References"]
        for item in sources.values():
            ref = f"- [{item['id']}] **{item['title']}**: {item['finding']}"
            if item["url"]:
                ref += f" ({item['url']})"
            lines.append(ref)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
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
