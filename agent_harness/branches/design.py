"""Design branch: WCAG contrast checker, design tokens, and wireframe spec builder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.tools import ToolSpec, tool
from .base import BranchPreset


def _hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    clean = hex_color.strip().lstrip("#")
    if len(clean) != 6:
        raise ValueError(f"Expected 6-digit hex color, got '{hex_color}'")
    return tuple(int(clean[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def _relative_luminance(rgb: tuple[float, float, float]) -> float:
    def _channel(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (_channel(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _build_design_tools(_workspace: Path) -> list[ToolSpec]:
    tokens: dict[str, dict[str, str]] = {"colors": {}, "typography": {}, "spacing": {}}
    sections: list[dict[str, Any]] = []

    @tool(description="Calculate WCAG 2.1 contrast ratio between two hex colors (e.g. '#111827' and '#FFFFFF').")
    def check_contrast(foreground: str, background: str) -> dict[str, Any]:
        l1 = _relative_luminance(_hex_to_rgb(foreground))
        l2 = _relative_luminance(_hex_to_rgb(background))
        lighter, darker = max(l1, l2), min(l1, l2)
        ratio = round((lighter + 0.05) / (darker + 0.05), 2)
        return {
            "foreground": foreground,
            "background": background,
            "ratio": ratio,
            "wcag_aa_normal": ratio >= 4.5,
            "wcag_aaa_normal": ratio >= 7.0,
            "wcag_aa_large": ratio >= 3.0,
        }

    @tool(description="Register a design token under category ('colors', 'typography', or 'spacing').")
    def set_design_token(category: str, name: str, value: str) -> dict[str, dict[str, str]]:
        tokens.setdefault(category, {})[name] = value
        return tokens

    @tool(description="Append a wireframe section specification (name, layout, components).")
    def add_wireframe_section(name: str, layout: str, components: list[str]) -> list[dict[str, Any]]:
        sections.append({"name": name, "layout": layout, "components": components})
        return sections

    @tool(description="Export the accumulated design tokens and wireframe sections as a structured spec.")
    def export_design_spec() -> dict[str, Any]:
        return {"tokens": tokens, "wireframe_sections": sections}

    return [check_contrast, set_design_token, add_wireframe_section, export_design_spec]


DESIGN_BRANCH = BranchPreset(
    name="design",
    title="Design & UX Agent",
    description="设计分支：WCAG 色彩对比度校验、Design Token 管理与页面线框结构生成。",
    system_prompt=(
        "You are a pragmatic UI/UX and visual systems designer. Validate accessibility contrast ratios, "
        "maintain consistent design tokens, and structure clear wireframe specifications."
    ),
    build_tools=_build_design_tools,
    default_max_steps=10,
)
