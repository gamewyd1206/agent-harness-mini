"""BranchPreset abstraction for multi-scenario agent configurations."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..core.hooks import BaseHook
from ..core.runner import AgentRunner
from ..core.tools import ToolRegistry, ToolSpec
from ..providers.base import BaseProvider


@dataclass
class BranchPreset:
    name: str
    title: str
    description: str
    system_prompt: str
    build_tools: Callable[[Path], list[ToolSpec]]
    default_max_steps: int = 10
    default_hooks: Callable[[bool], list[BaseHook]] = field(default_factory=lambda: (lambda _auto: []))

    def create_runner(
        self,
        provider: BaseProvider,
        *,
        workspace: str | Path = ".",
        auto_approve: bool = False,
        extra_hooks: list[BaseHook] | None = None,
        trace_dir: str | Path | None = "traces",
        max_steps: int | None = None,
        max_total_tokens: int | None = None,
    ) -> AgentRunner:
        ws = Path(workspace).resolve()
        ws.mkdir(parents=True, exist_ok=True)
        registry = ToolRegistry(self.build_tools(ws))
        hooks = list(self.default_hooks(auto_approve))
        if extra_hooks:
            hooks.extend(extra_hooks)
        return AgentRunner(
            provider=provider,
            tools=registry,
            system_prompt=self.system_prompt,
            branch_name=self.name,
            max_steps=max_steps or self.default_max_steps,
            max_total_tokens=max_total_tokens,
            hooks=hooks,
            trace_dir=trace_dir,
        )
