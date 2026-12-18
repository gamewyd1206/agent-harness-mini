"""Coding branch: workspace-scoped file I/O, grep search, and guarded shell execution."""

from __future__ import annotations

from pathlib import Path
import subprocess

from ..core.hooks import ConfirmDangerousToolHook
from ..core.tools import ToolSpec, tool
from .base import BranchPreset


def _resolve_in_workspace(workspace: Path, rel_path: str) -> Path:
    target = (workspace / rel_path).resolve()
    try:
        target.relative_to(workspace)
    except ValueError as exc:
        raise PermissionError(f"Path escapes workspace: {rel_path}") from exc
    return target


def _build_coding_tools(workspace: Path) -> list[ToolSpec]:
    @tool(description="List files inside a workspace-relative directory.")
    def list_files(directory: str = ".") -> list[str]:
        target = _resolve_in_workspace(workspace, directory)
        if not target.exists():
            return []
        entries = []
        for p in sorted(target.iterdir()):
            if p.name.startswith("."):
                continue
            rel = str(p.relative_to(workspace))
            entries.append(rel + ("/" if p.is_dir() else ""))
        return entries[:200]

    @tool(description="Read UTF-8 text from a file inside the workspace.")
    def read_file(path: str, max_chars: int = 8000) -> str:
        target = _resolve_in_workspace(workspace, path)
        return target.read_text(encoding="utf-8")[:max_chars]

    @tool(description="Write UTF-8 text to a file inside the workspace.", dangerous=True)
    def write_file(path: str, content: str) -> str:
        target = _resolve_in_workspace(workspace, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to {path}"

    @tool(description="Search for a substring across text files in the workspace.")
    def grep_files(query: str, directory: str = ".") -> list[str]:
        target = _resolve_in_workspace(workspace, directory)
        matches: list[str] = []
        for file_path in sorted(target.rglob("*")):
            if not file_path.is_file() or any(part.startswith(".") for part in file_path.parts):
                continue
            try:
                lines = file_path.read_text(encoding="utf-8").splitlines()
            except Exception:
                continue
            for lineno, line in enumerate(lines, start=1):
                if query in line:
                    rel = file_path.relative_to(workspace)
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
            timeout=15,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip()
        return f"[exit={proc.returncode}]\n{out[:4000]}"

    return [list_files, read_file, write_file, grep_files, run_command]


CODING_BRANCH = BranchPreset(
    name="coding",
    title="Coding Agent",
    description="编码分支：沙箱目录读写、代码搜索与带人工确认（HITL）的命令执行。",
    system_prompt=(
        "You are a disciplined software engineering agent. Inspect files before modifying them, "
        "make minimal targeted edits, and verify changes with tests."
    ),
    build_tools=_build_coding_tools,
    default_max_steps=12,
    default_hooks=lambda auto_approve: [ConfirmDangerousToolHook(auto_approve=auto_approve)],
)
