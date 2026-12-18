"""JSONL trace recording, replay inspection, and lightweight eval harness."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable


class TraceRecorder:
    """Appends structured run events to a JSONL file."""

    def __init__(self, trace_dir: str | Path, run_id: str) -> None:
        self.trace_dir = Path(trace_dir)
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.trace_dir / f"{run_id}.jsonl"

    def record(self, event_type: str, payload: dict[str, Any]) -> None:
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": event_type,
            "payload": payload,
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def load_trace(trace_path: str | Path) -> list[dict[str, Any]]:
    path = Path(trace_path)
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def format_trace_summary(trace_path: str | Path) -> str:
    events = load_trace(trace_path)
    lines = [f"Trace: {trace_path} ({len(events)} events)"]
    for idx, item in enumerate(events, start=1):
        ev = item.get("event", "unknown")
        payload = item.get("payload", {})
        if ev == "run_start":
            lines.append(f"  {idx}. START branch={payload.get('branch')} provider={payload.get('provider')}")
        elif ev == "tool_result":
            lines.append(
                f"  {idx}. TOOL {payload.get('name')} ok={payload.get('ok')} "
                f"duration_ms={payload.get('duration_ms', 0):.1f}"
            )
        elif ev == "run_end":
            lines.append(
                f"  {idx}. END reason={payload.get('stopped_reason')} steps={payload.get('steps')} "
                f"tokens={payload.get('total_tokens', 0)}"
            )
        else:
            lines.append(f"  {idx}. {ev.upper()} step={payload.get('step', '-')}")
    return "\n".join(lines)


@dataclass
class EvalCase:
    name: str
    prompt: str
    expected_substrings: list[str] = field(default_factory=list)
    required_tools: list[str] = field(default_factory=list)
    max_steps: int = 8


@dataclass
class EvalOutcome:
    name: str
    passed: bool
    reasons: list[str] = field(default_factory=list)
    steps: int = 0
    tools_used: list[str] = field(default_factory=list)


def evaluate_case(run_fn: Callable[[str], Any], case: EvalCase) -> EvalOutcome:
    """Run a single EvalCase against any runner callable returning RunResult."""
    result = run_fn(case.prompt)
    reasons: list[str] = []
    tools_used: list[str] = []

    for msg in result.messages:
        if msg.role == "tool" and msg.name:
            tools_used.append(msg.name)

    if result.steps > case.max_steps:
        reasons.append(f"steps {result.steps} > max_steps {case.max_steps}")

    for sub in case.expected_substrings:
        if sub not in result.final_output:
            reasons.append(f"missing expected substring: {sub!r}")

    for tool_name in case.required_tools:
        if tool_name not in tools_used:
            reasons.append(f"required tool not called: {tool_name!r}")

    return EvalOutcome(
        name=case.name,
        passed=not reasons,
        reasons=reasons,
        steps=result.steps,
        tools_used=tools_used,
    )
