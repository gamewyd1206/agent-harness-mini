"""Creative branch: worldbuilding lorebook, story beat tracker, and style checker."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

from ..core.tools import ToolSpec, tool
from ..core.types import RunContext
from .base import BranchPreset


def _scope_key(ctx: RunContext | None) -> tuple[str, str]:
    return (ctx.tenant_id, ctx.user_id) if ctx is not None else ("default", "anonymous")


def _build_creative_tools(_workspace: Path) -> list[ToolSpec]:
    lock = threading.Lock()
    state_by_scope: dict[tuple[str, str], dict[str, Any]] = {}

    def _bucket(ctx: RunContext | None) -> dict[str, Any]:
        key = _scope_key(ctx)
        bucket = state_by_scope.get(key)
        if bucket is None:
            bucket = {"lorebook": {}, "beats": []}
            state_by_scope[key] = bucket
        return bucket

    @tool(description="Save or update a character, faction, or worldbuilding lore entry.")
    def save_lore(entry_name: str, details: str, ctx: RunContext | None = None) -> str:
        with lock:
            lorebook = _bucket(ctx)["lorebook"]
            lorebook[entry_name] = details
            return f"Saved lore entry '{entry_name}' (total entries: {len(lorebook)})."

    @tool(description="Retrieve all saved lorebook entries or one specific entry by name.")
    def get_lore(entry_name: str = "", ctx: RunContext | None = None) -> dict[str, str] | str:
        with lock:
            lorebook = _bucket(ctx)["lorebook"]
            if entry_name:
                return lorebook.get(entry_name, f"Lore entry '{entry_name}' not found.")
            return dict(lorebook)

    @tool(description="Add a plot or campaign beat to the creative outline.")
    def add_story_beat(title: str, summary: str, ctx: RunContext | None = None) -> list[dict[str, Any]]:
        with lock:
            beats = _bucket(ctx)["beats"]
            beats.append({"index": len(beats) + 1, "title": title, "summary": summary})
            return [dict(b) for b in beats]

    @tool(description="Check a draft text against banned cliches and basic length statistics.")
    def check_style_constraints(text: str, banned_phrases: list[str] | None = None) -> dict[str, Any]:
        banned = banned_phrases or []
        hits = [phrase for phrase in banned if phrase in text]
        return {
            "char_count": len(text),
            "line_count": len(text.splitlines()),
            "banned_hits": hits,
            "passed": not hits,
        }

    return [save_lore, get_lore, add_story_beat, check_style_constraints]


CREATIVE_BRANCH = BranchPreset(
    name="creative",
    title="Creative & Storytelling Agent",
    description="创意分支：设定集/世界观管理、剧情节拍大纲与文风/禁用词检查。",
    system_prompt=(
        "You are an imaginative creative partner for fiction, branding, and concept ideation. "
        "Keep lore consistent, structure vivid story beats, and avoid generic cliches."
    ),
    build_tools=_build_creative_tools,
    default_max_steps=10,
)
