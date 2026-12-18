"""Minimal, budget- and depth-bounded subagent delegation primitive."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

from ..providers.base import BaseProvider
from ..providers.router import CostLedger
from .hooks import BaseHook
from .quota import QuotaManager
from .runner import AgentRunner
from .storage import ArtifactStore, TraceSink
from .tools import ToolRegistry, ToolSpec, tool
from .types import RunContext


@dataclass
class SubagentConfig:
    """Guardrails controlling recursive depth, steps, budget, and allowed branches for subagents."""

    max_depth: int = 2
    default_max_steps: int = 6
    max_cost_usd: float | None = None
    max_total_tokens: int | None = None
    allowed_branches: tuple[str, ...] = ()
    inherit_hooks: bool = True

    def __post_init__(self) -> None:
        self.allowed_branches = tuple(self.allowed_branches)


def create_subagent_tool(
    provider: BaseProvider,
    *,
    workspace: str | Path = ".",
    branches: dict[str, Any] | None = None,
    config: SubagentConfig | None = None,
    hooks: list[BaseHook] | None = None,
    trace_sink: TraceSink | None = None,
    trace_dir: str | Path | None = None,
    cost_ledger: CostLedger | None = None,
    quota_manager: QuotaManager | None = None,
    artifact_store: ArtifactStore | None = None,
    tool_name: str = "spawn_subagent",
) -> ToolSpec:
    """Create a depth- and budget-bounded subagent delegation tool using an isolated context."""
    cfg = config or SubagentConfig()
    ws = Path(workspace).resolve()

    @tool(
        name=tool_name,
        description=(
            "Delegate a focused sub-task to an isolated child agent branch and return its summary, "
            "token usage, and stopped reason."
        ),
    )
    def spawn_subagent(
        task: Annotated[str, "Clear, self-contained task description for the child agent"],
        branch: Annotated[str, "Target scenario branch name (e.g. general, coding, design, creative, research)"] = "general",
        max_steps: Annotated[int | None, "Optional step cap (clamped to subagent config)"] = None,
        ctx: RunContext | None = None,
    ) -> dict[str, Any]:
        parent_ctx = ctx or RunContext()
        depth = int(parent_ctx.metadata.get("_subagent_depth", 0))
        if depth >= cfg.max_depth:
            raise PermissionError(f"Subagent max depth ({cfg.max_depth}) reached.")
        if cfg.allowed_branches and branch not in cfg.allowed_branches:
            raise PermissionError(
                f"Branch '{branch}' is not in allowed_branches {cfg.allowed_branches!r}."
            )

        if branches is not None:
            if branch not in branches:
                raise KeyError(f"Unknown branch '{branch}'.")
            preset = branches[branch]
        else:
            from ..branches import get_branch

            preset = get_branch(branch)

        child_ctx = RunContext(
            tenant_id=parent_ctx.tenant_id,
            user_id=parent_ctx.user_id,
            trace_id=parent_ctx.trace_id,
            roles=parent_ctx.roles,
            metadata={
                **parent_ctx.metadata,
                "_subagent_depth": depth + 1,
                "parent_subagent": True,
            },
        )

        child_hooks: list[BaseHook] = []
        if cfg.inherit_hooks:
            child_hooks = list(hooks) if hooks is not None else list(preset.default_hooks(True))

        effective_steps = cfg.default_max_steps
        if max_steps is not None:
            effective_steps = max(1, min(int(max_steps), cfg.default_max_steps))

        child_runner = AgentRunner(
            provider=provider,
            tools=ToolRegistry(preset.build_tools(ws), artifact_store=artifact_store),
            system_prompt=preset.system_prompt,
            branch_name=f"{preset.name}:sub",
            max_steps=effective_steps,
            max_total_tokens=cfg.max_total_tokens,
            max_cost_usd=cfg.max_cost_usd,
            cost_ledger=cost_ledger,
            hooks=child_hooks,
            trace_sink=trace_sink,
            trace_dir=trace_dir,
            quota_manager=quota_manager,
        )
        res = child_runner.run(task, context=child_ctx)
        return {
            "branch": branch,
            "depth": depth + 1,
            "stopped_reason": res.stopped_reason,
            "steps": res.steps,
            "total_tokens": res.usage.total_tokens,
            "cost_usd": res.cost_usd,
            "output": res.final_output,
        }

    return spawn_subagent
