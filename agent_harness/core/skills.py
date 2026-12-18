"""Zero-dependency progressive SKILL.md discovery and on-demand loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Annotated, Iterable

from .tools import ToolSpec, tool


@dataclass
class Skill:
    """Metadata and optional lazy body for an agent skill."""

    name: str
    description: str
    path: Path | None = None
    body: str = ""


def _parse_skill_markdown(text: str, fallback_name: str) -> tuple[str, str, str]:
    normalized = text.replace("\r\n", "\n")
    name = fallback_name
    description = ""
    body = normalized

    if normalized.startswith("---\n"):
        end_idx = normalized.find("\n---", 4)
        if end_idx != -1:
            header = normalized[4:end_idx]
            rest = normalized[end_idx + 4 :]
            if rest.startswith("\n"):
                rest = rest[1:]
            body = rest
            for raw_line in header.splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or ":" not in line:
                    continue
                key, val = line.split(":", 1)
                key = key.strip().lower()
                val = val.strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
                    val = val[1:-1]
                if key == "name" and val:
                    name = val
                elif key == "description":
                    description = val

    if not description:
        for line in body.splitlines():
            stripped = line.strip().lstrip("#").strip()
            if stripped:
                description = stripped[:160]
                break
    return name, description or f"Skill '{name}'", body.strip()


class SkillRegistry:
    """Discovers SKILL.md files and exposes a compact index + on-demand loader tool."""

    def __init__(self, skills: list[Skill] | None = None) -> None:
        self._lock = threading.RLock()
        self._skills: dict[str, Skill] = {}
        if skills:
            for sk in skills:
                self.register(sk)

    def register(self, skill: Skill) -> Skill:
        with self._lock:
            self._skills[skill.name] = skill
        return skill

    def discover(self, directories: Iterable[str | Path] | str | Path) -> list[Skill]:
        dirs = [directories] if isinstance(directories, (str, Path)) else list(directories)
        discovered: list[Skill] = []
        for raw_dir in dirs:
            base = Path(raw_dir)
            if not base.is_dir():
                continue
            candidates: list[tuple[Path, str]] = []
            for p in sorted(base.glob("*/SKILL.md")):
                if p.is_file():
                    candidates.append((p, p.parent.name))
            for p in sorted(base.glob("*.skill.md")):
                if p.is_file():
                    candidates.append((p, p.stem.removesuffix(".skill")))
            for path, fallback in candidates:
                text = path.read_text(encoding="utf-8")
                name, desc, _ = _parse_skill_markdown(text, fallback)
                skill = Skill(name=name, description=desc, path=path, body="")
                self.register(skill)
                discovered.append(skill)
        return discovered

    def get(self, name: str) -> Skill | None:
        with self._lock:
            return self._skills.get(name)

    def list_skills(self) -> list[Skill]:
        with self._lock:
            return list(self._skills.values())

    def names(self) -> list[str]:
        with self._lock:
            return list(self._skills.keys())

    def load_body(self, name: str) -> str:
        with self._lock:
            skill = self._skills.get(name)
            if skill is None:
                raise KeyError(f"Unknown skill '{name}'. Available: {', '.join(self._skills.keys())}")
            if not skill.body and skill.path is not None:
                text = skill.path.read_text(encoding="utf-8")
                _, _, body = _parse_skill_markdown(text, skill.name)
                skill.body = body
            return skill.body

    def prompt_index(self) -> str:
        with self._lock:
            if not self._skills:
                return ""
            lines = ["<available_skills>"]
            for skill in self._skills.values():
                lines.append(f"- {skill.name}: {skill.description}")
            lines.append("</available_skills>")
            return "\n".join(lines)

    def build_tool(self, tool_name: str = "load_skill") -> ToolSpec:
        registry = self

        @tool(
            name=tool_name,
            description="Load the full instructions/SOP for a named skill from <available_skills>.",
        )
        def load_skill(name: Annotated[str, "Exact skill name to load"]) -> str:
            return registry.load_body(name)

        return load_skill
