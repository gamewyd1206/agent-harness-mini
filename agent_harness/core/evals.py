"""Regression evaluation suite, structured reports, and CI release-gate comparison."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Callable

from .trace import EvalCase
from .types import RunResult


EvalCheck = Callable[[RunResult], tuple[bool, str]]


@dataclass
class SuiteCase:
    """Evaluation case supporting business checks, cost/step limits, and stopped-reason assertions."""

    name: str
    prompt: str
    expected_substrings: list[str] = field(default_factory=list)
    required_tools: list[str] = field(default_factory=list)
    max_steps: int = 8
    max_cost_usd: float | None = None
    expected_stopped_reason: str | None = "completed"
    checks: list[EvalCheck] = field(default_factory=list)
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self.tags = tuple(self.tags)


@dataclass
class CaseResult:
    name: str
    passed: bool
    reasons: list[str] = field(default_factory=list)
    steps: int = 0
    duration_ms: float = 0.0
    total_tokens: int = 0
    cost_usd: float = 0.0
    tools_used: list[str] = field(default_factory=list)
    stopped_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "reasons": list(self.reasons),
            "steps": self.steps,
            "duration_ms": self.duration_ms,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
            "tools_used": list(self.tools_used),
            "stopped_reason": self.stopped_reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CaseResult":
        return cls(
            name=data["name"],
            passed=bool(data["passed"]),
            reasons=list(data.get("reasons") or []),
            steps=int(data.get("steps", 0)),
            duration_ms=float(data.get("duration_ms", 0.0)),
            total_tokens=int(data.get("total_tokens", 0)),
            cost_usd=float(data.get("cost_usd", 0.0)),
            tools_used=list(data.get("tools_used") or []),
            stopped_reason=str(data.get("stopped_reason", "")),
        )


@dataclass
class EvalReport:
    suite_name: str
    version: str
    results: list[CaseResult] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed_count(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def pass_rate(self) -> float:
        return (self.passed_count / self.total) if self.total else 0.0

    @property
    def avg_steps(self) -> float:
        return (sum(r.steps for r in self.results) / self.total) if self.total else 0.0

    @property
    def avg_duration_ms(self) -> float:
        return (sum(r.duration_ms for r in self.results) / self.total) if self.total else 0.0

    @property
    def total_tokens(self) -> int:
        return sum(r.total_tokens for r in self.results)

    @property
    def total_cost_usd(self) -> float:
        return sum(r.cost_usd for r in self.results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "version": self.version,
            "summary": {
                "total": self.total,
                "passed": self.passed_count,
                "pass_rate": self.pass_rate,
                "avg_steps": self.avg_steps,
                "avg_duration_ms": self.avg_duration_ms,
                "total_tokens": self.total_tokens,
                "total_cost_usd": self.total_cost_usd,
            },
            "results": [r.to_dict() for r in self.results],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvalReport":
        return cls(
            suite_name=data["suite_name"],
            version=str(data.get("version", "unknown")),
            results=[CaseResult.from_dict(r) for r in data.get("results") or []],
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "EvalReport":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    def to_markdown(self) -> str:
        lines = [
            f"## EvalReport: {self.suite_name} (`{self.version}`)",
            "",
            f"- Pass rate: **{self.passed_count}/{self.total}** ({self.pass_rate:.1%})",
            f"- Avg steps: `{self.avg_steps:.2f}` | Avg duration: `{self.avg_duration_ms:.1f}ms`",
            f"- Total tokens: `{self.total_tokens}` | Total cost: `${self.total_cost_usd:.6f}`",
            "",
            "| Case | Status | Steps | Tokens | Cost | Reasons |",
            "| :--- | :--- | ---: | ---: | ---: | :--- |",
        ]
        for r in self.results:
            status = "PASS" if r.passed else "FAIL"
            reasons = "; ".join(r.reasons) if r.reasons else "-"
            lines.append(
                f"| {r.name} | {status} | {r.steps} | {r.total_tokens} | ${r.cost_usd:.6f} | {reasons} |"
            )
        return "\n".join(lines)


@dataclass
class EvalDiff:
    baseline_version: str
    candidate_version: str
    baseline_pass_rate: float
    candidate_pass_rate: float
    pass_rate_delta: float
    token_delta: int
    cost_delta: float
    newly_failed: list[str]
    newly_passed: list[str]
    gate_passed: bool
    gate_reasons: list[str] = field(default_factory=list)

    def to_markdown(self) -> str:
        status = "PASSED" if self.gate_passed else "BLOCKED"
        lines = [
            f"## EvalDiff: `{self.baseline_version}` -> `{self.candidate_version}` (**{status}**)",
            "",
            f"- Pass rate: `{self.baseline_pass_rate:.1%}` -> `{self.candidate_pass_rate:.1%}` (delta `{self.pass_rate_delta:+.1%}`)",
            f"- Token delta: `{self.token_delta:+d}` | Cost delta: `${self.cost_delta:+.6f}`",
            f"- Newly failed: {self.newly_failed or 'none'}",
            f"- Newly passed: {self.newly_passed or 'none'}",
        ]
        if self.gate_reasons:
            lines.append(f"- Gate reasons: {'; '.join(self.gate_reasons)}")
        return "\n".join(lines)


class EvalSuite:
    """Runs a collection of SuiteCase/EvalCase items and builds an EvalReport."""

    def __init__(self, name: str, cases: list[SuiteCase | EvalCase]) -> None:
        self.name = name
        self.cases: list[SuiteCase] = []
        for item in cases:
            if isinstance(item, SuiteCase):
                self.cases.append(item)
            else:
                self.cases.append(
                    SuiteCase(
                        name=item.name,
                        prompt=item.prompt,
                        expected_substrings=list(item.expected_substrings),
                        required_tools=list(item.required_tools),
                        max_steps=item.max_steps,
                        expected_stopped_reason=None,
                    )
                )

    def run(self, run_fn: Callable[[str], RunResult], *, version: str = "current") -> EvalReport:
        results: list[CaseResult] = []
        for case in self.cases:
            t0 = time.perf_counter()
            res = run_fn(case.prompt)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            tools_used = [m.name for m in res.messages if m.role == "tool" and m.name]

            reasons: list[str] = []
            if case.expected_stopped_reason is not None and res.stopped_reason != case.expected_stopped_reason:
                reasons.append(
                    f"stopped_reason {res.stopped_reason!r} != expected {case.expected_stopped_reason!r}"
                )
            if res.steps > case.max_steps:
                reasons.append(f"steps {res.steps} > max_steps {case.max_steps}")
            if case.max_cost_usd is not None and res.cost_usd > case.max_cost_usd:
                reasons.append(f"cost ${res.cost_usd:.6f} > max_cost ${case.max_cost_usd:.6f}")
            for sub in case.expected_substrings:
                if sub not in res.final_output:
                    reasons.append(f"missing expected substring: {sub!r}")
            for tool_name in case.required_tools:
                if tool_name not in tools_used:
                    reasons.append(f"required tool not called: {tool_name!r}")
            for check in case.checks:
                ok, msg = check(res)
                if not ok:
                    reasons.append(msg or "custom check failed")

            results.append(
                CaseResult(
                    name=case.name,
                    passed=not reasons,
                    reasons=reasons,
                    steps=res.steps,
                    duration_ms=elapsed_ms,
                    total_tokens=res.usage.total_tokens,
                    cost_usd=res.cost_usd,
                    tools_used=tools_used,
                    stopped_reason=res.stopped_reason,
                )
            )
        return EvalReport(suite_name=self.name, version=version, results=results)


def compare_reports(
    baseline: EvalReport,
    candidate: EvalReport,
    *,
    min_pass_rate: float | None = None,
    max_regression: float = 0.0,
    allow_case_regressions: bool = False,
) -> EvalDiff:
    """Compare baseline and candidate EvalReports and enforce release gate thresholds."""
    base_map = {r.name: r.passed for r in baseline.results}
    cand_map = {r.name: r.passed for r in candidate.results}

    newly_failed = sorted(name for name, was_ok in base_map.items() if was_ok and cand_map.get(name) is False)
    newly_passed = sorted(name for name, was_ok in base_map.items() if not was_ok and cand_map.get(name) is True)

    pass_rate_delta = candidate.pass_rate - baseline.pass_rate
    token_delta = candidate.total_tokens - baseline.total_tokens
    cost_delta = candidate.total_cost_usd - baseline.total_cost_usd

    gate_reasons: list[str] = []
    if min_pass_rate is not None and candidate.pass_rate < min_pass_rate:
        gate_reasons.append(
            f"candidate pass_rate {candidate.pass_rate:.1%} < min_pass_rate {min_pass_rate:.1%}"
        )
    if -pass_rate_delta > max_regression:
        gate_reasons.append(
            f"pass_rate regressed by {-pass_rate_delta:.1%} > max_regression {max_regression:.1%}"
        )
    if not allow_case_regressions and newly_failed:
        gate_reasons.append(f"newly failed case(s): {', '.join(newly_failed)}")

    return EvalDiff(
        baseline_version=baseline.version,
        candidate_version=candidate.version,
        baseline_pass_rate=baseline.pass_rate,
        candidate_pass_rate=candidate.pass_rate,
        pass_rate_delta=pass_rate_delta,
        token_delta=token_delta,
        cost_delta=cost_delta,
        newly_failed=newly_failed,
        newly_passed=newly_passed,
        gate_passed=not gate_reasons,
        gate_reasons=gate_reasons,
    )
