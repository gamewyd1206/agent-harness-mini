"""Registry of built-in multi-scenario branches."""

from __future__ import annotations

from .base import BranchPreset
from .coding import CODING_BRANCH
from .creative import CREATIVE_BRANCH
from .design import DESIGN_BRANCH
from .general import GENERAL_BRANCH
from .research import RESEARCH_BRANCH

BRANCHES: dict[str, BranchPreset] = {
    "general": GENERAL_BRANCH,
    "coding": CODING_BRANCH,
    "design": DESIGN_BRANCH,
    "creative": CREATIVE_BRANCH,
    "research": RESEARCH_BRANCH,
}


def get_branch(name: str) -> BranchPreset:
    key = name.strip().lower()
    if key not in BRANCHES:
        raise ValueError(f"Unknown branch '{name}'. Available: {', '.join(BRANCHES.keys())}")
    return BRANCHES[key]


def list_branches() -> list[BranchPreset]:
    return list(BRANCHES.values())


__all__ = [
    "BRANCHES",
    "BranchPreset",
    "CODING_BRANCH",
    "CREATIVE_BRANCH",
    "DESIGN_BRANCH",
    "GENERAL_BRANCH",
    "RESEARCH_BRANCH",
    "get_branch",
    "list_branches",
]
