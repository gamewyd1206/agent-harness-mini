"""Command-line interface for agent-harness-mini."""

from __future__ import annotations

import argparse
import sys

from .branches import get_branch, list_branches
from .core import ConsoleLoggerHook, format_trace_summary
from .providers import create_provider


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agent-harness",
        description="agent-harness-mini: small, transparent, multi-branch Python agent harness",
    )
    parser.add_argument("prompt", nargs="?", help="User prompt to execute")
    parser.add_argument("--branch", default="general", help="Scenario branch (general|coding|design|creative|research)")
    parser.add_argument("--provider", default="mock", help="Provider spec (e.g. mock, openai:gpt-4o-mini, deepseek:deepseek-chat, gemini:gemini-2.5-flash, anthropic:claude-sonnet-4-20250514)")
    parser.add_argument("--base-url", default=None, help="Optional custom OpenAI-compatible base URL")
    parser.add_argument("--workspace", default=".", help="Workspace directory for file/research tools")
    parser.add_argument("--trace-dir", default="traces", help="Directory for JSONL trace files")
    parser.add_argument("--auto-approve", action="store_true", help="Skip interactive confirmation for dangerous tools")
    parser.add_argument("--list-branches", action="store_true", help="List available scenario branches and exit")
    parser.add_argument("--replay", default=None, help="Inspect a saved JSONL trace file and exit")
    parser.add_argument("--quiet", action="store_true", help="Disable step-by-step console logging")

    args = parser.parse_args(argv)

    if args.list_branches:
        for b in list_branches():
            print(f"- {b.name:<10} | {b.title:<28} | {b.description}")
        return 0

    if args.replay:
        print(format_trace_summary(args.replay))
        return 0

    if not args.prompt:
        parser.error("Please provide a prompt, or use --list-branches / --replay.")

    branch = get_branch(args.branch)
    provider = create_provider(args.provider, base_url=args.base_url)
    extra_hooks = [] if args.quiet else [ConsoleLoggerHook()]

    runner = branch.create_runner(
        provider=provider,
        workspace=args.workspace,
        auto_approve=args.auto_approve,
        extra_hooks=extra_hooks,
        trace_dir=args.trace_dir,
    )
    result = runner.run(args.prompt)

    print("\n=== Final Output ===")
    print(result.final_output)
    print(f"\n[run_id={result.run_id} | branch={result.branch} | steps={result.steps} | reason={result.stopped_reason} | tokens={result.usage.total_tokens}]")
    if result.trace_path:
        print(f"[trace={result.trace_path}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
