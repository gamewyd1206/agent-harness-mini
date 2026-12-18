"""Coding branch: workspace-scoped file I/O, grep search, and guarded shell execution."""

from __future__ import annotations

from pathlib import Path
import subprocess

from ..core.hooks import ConfirmDangerousToolHook
from ..core.tools import ToolSpec, tool
from .base import BranchPreset


def _resolve_in_workspace(workspace: Path, rel_path: str) -> Path:
    base = workspace.resolve()
    target = (base / rel_path).resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise PermissionError(f"Path escapes workspace: {rel_path}") from exc
    return target


_IGNORED_DIRS = frozenset(
    {"__pycache__", "node_modules", ".git", ".venv", "venv", "dist", "build", ".pytest_cache"}
)


def _is_ignored_path(rel_path: Path) -> bool:
    return any(part.startswith(".") or part in _IGNORED_DIRS for part in rel_path.parts)


def _build_coding_tools(workspace: Path) -> list[ToolSpec]:
    @tool(description="List files inside a workspace-relative directory.")
    def list_files(directory: str = ".") -> list[str]:
        target = _resolve_in_workspace(workspace, directory)
        if not target.exists():
            return []
        entries = []
        for p in sorted(target.iterdir()):
            if p.name.startswith(".") or p.name in _IGNORED_DIRS:
                continue
            rel = str(p.relative_to(workspace.resolve()))
            entries.append(rel + ("/" if p.is_dir() else ""))
        return entries[:200]

    @tool(description="Read UTF-8 text from a file with 1-based line numbers and optional line range.")
    def read_file(
        path: str,
        start_line: int = 1,
        end_line: int | None = None,
        max_chars: int = 8000,
    ) -> str:
        target = _resolve_in_workspace(workspace, path)
        lines = target.read_text(encoding="utf-8").splitlines()
        start = max(1, start_line)
        stop = len(lines) if end_line is None else min(len(lines), end_line)
        if start > stop or not lines:
            return ""
        numbered = [f"{lineno}: {lines[lineno - 1]}" for lineno in range(start, stop + 1)]
        return "\n".join(numbered)[:max_chars]

    @tool(description="Write UTF-8 text to a file inside the workspace.", dangerous=True)
    def write_file(path: str, content: str) -> str:
        target = _resolve_in_workspace(workspace, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to {path}"

    @tool(description="Make a targeted search-and-replace edit in a workspace file.", dangerous=True)
    def edit_file(path: str, old_text: str, new_text: str, replace_all: bool = False) -> str:
        if not old_text:
            raise ValueError("old_text must be non-empty.")
        target = _resolve_in_workspace(workspace, path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        original = target.read_text(encoding="utf-8")
        count = original.count(old_text)
        if count == 0:
            raise ValueError(f"Target text not found in {path}.")
        if count > 1 and not replace_all:
            raise ValueError(
                f"Target text matched {count} times in {path}; provide more context or set replace_all=True."
            )
        updated = original.replace(old_text, new_text) if replace_all else original.replace(old_text, new_text, 1)
        applied = count if replace_all else 1
        target.write_text(updated, encoding="utf-8")
        return f"Updated {path} ({applied} replacement(s))."

    @tool(description="Search for a substring across text files in the workspace.")
    def grep_files(query: str, directory: str = ".", case_sensitive: bool = True) -> list[str]:
        target = _resolve_in_workspace(workspace, directory)
        matches: list[str] = []
        needle = query if case_sensitive else query.lower()
        for file_path in sorted(target.rglob("*")):
            if not file_path.is_file():
                continue
            rel = file_path.relative_to(workspace.resolve())
            if _is_ignored_path(rel):
                continue
            try:
                lines = file_path.read_text(encoding="utf-8").splitlines()
            except Exception:
                continue
            for lineno, line in enumerate(lines, start=1):
                haystack = line if case_sensitive else line.lower()
                if needle in haystack:
                    matches.append(f"{rel}:{lineno}: {line.strip()}")
                    if len(matches) >= 50:
                        return matches
        return matches

    @tool(description="Run a shell command inside the workspace with a short timeout.", dangerous=True, timeout_s=20.0)
    def run_command(command: str) -> str:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=str(workspace),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip()
        return f"[exit={proc.returncode}]\n{out[:4000]}"

    return [list_files, read_file, write_file, edit_file, grep_files, run_command]


CODING_BRANCH = BranchPreset(
    name="coding",
    title="Coding Agent",
    description="编码分支：沙箱目录读写、精准局部编辑、代码搜索与带人工确认（HITL）的命令执行。",
    system_prompt=(
        "You are a disciplined software engineering agent. Inspect files with read_file (using line ranges for large files) "
        "before modifying them, prefer edit_file for minimal targeted edits, and verify changes with tests."
    ),
    build_tools=_build_coding_tools,
    default_max_steps=12,
    default_hooks=lambda auto_approve: [ConfirmDangerousToolHook(auto_approve=auto_approve)],
)
