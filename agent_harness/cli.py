"""Command-line interface for agent-harness-mini."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .branches import get_branch, list_branches
from .core import (
    ConsoleLoggerHook,
    DeliveryPipeline,
    FileGoalStore,
    FileOutputSink,
    FileSessionStore,
    GoalRunner,
    GoalSpec,
    HarnessHTTPServer,
    OutputSink,
    Session,
    WebhookOutputSink,
    command_verifier,
    format_trace_summary,
    load_runner_from_config,
)
from .providers import create_provider, load_dotenv


def main(argv: list[str] | None = None) -> int:
    load_dotenv()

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
    parser.add_argument("--session", default=None, help="Path to a JSONL session file to resume/save multi-turn state")
    parser.add_argument("-i", "--interactive", action="store_true", help="Start an interactive multi-turn REPL")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max steps per turn")
    parser.add_argument("--max-tokens", type=int, default=None, help="Stop early if total tokens exceed this budget")
    parser.add_argument("--output", default=None, help="Deliver final RunResult to file path template (e.g. outputs/{run_id}.md)")
    parser.add_argument("--output-format", default="markdown", choices=["markdown", "json", "text", "jsonl", "csv"], help="Output format for --output")
    parser.add_argument("--webhook", default=None, help="Deliver final RunResult JSON payload to an HTTP webhook URL")
    parser.add_argument("--dry-run", action="store_true", help="Simulate dangerous tools without executing side effects")
    parser.add_argument("--stream", action="store_true", help="Stream model text deltas live to stdout")
    parser.add_argument("--config", default=None, help="Load enterprise AgentRunner from a JSON config file")
    parser.add_argument("--serve", default=None, help="Start HTTP microservice on host:port (e.g. 0.0.0.0:8080)")
    parser.add_argument("--api-key", default=None, help="Optional Bearer/X-API-Key secret for --serve")
    parser.add_argument("--auto-approve", action="store_true", help="Skip interactive confirmation for dangerous tools")
    parser.add_argument("--list-branches", action="store_true", help="List available scenario branches and exit")
    parser.add_argument("--replay", default=None, help="Inspect a saved JSONL trace file and exit")
    parser.add_argument("--quiet", action="store_true", help="Disable step-by-step console logging")
    parser.add_argument("--goal", action="store_true", help="Run prompt in unattended Goal Mode until verified or bounded")
    parser.add_argument("--resume-goal", default=None, help="Resume an existing goal_id from --goal-store")
    parser.add_argument("--goal-store", default="goals", help="Directory for GoalState and Goal session checkpoints")
    parser.add_argument("--max-cycles", type=int, default=10, help="Max autonomous cycles in --goal mode")
    parser.add_argument("--max-wall-seconds", type=float, default=None, help="Max wall-clock seconds in --goal mode")
    parser.add_argument("--max-cost", type=float, default=None, help="Cumulative USD cost budget in --goal mode")
    parser.add_argument("--verify-cmd", default=None, help="Shell command that must exit 0 to verify --goal completion")
    parser.add_argument("--progress-every", type=int, default=1, help="Push progress sinks every N cycles in --goal mode")

    args = parser.parse_args(argv)

    if args.list_branches:
        for b in list_branches():
            print(f"- {b.name:<10} | {b.title:<28} | {b.description}")
        return 0

    if args.replay:
        print(format_trace_summary(args.replay))
        return 0

    if not args.prompt and not args.interactive and not args.serve and not args.resume_goal:
        parser.error("Please provide a prompt, use --interactive, --serve, --resume-goal, or --list-branches / --replay.")

    extra_hooks = [] if args.quiet else [ConsoleLoggerHook()]
    if args.config:
        runner = load_runner_from_config(args.config)
        for h in extra_hooks:
            runner.hooks.add(h)
        branch = get_branch(runner.branch_name) if runner.branch_name else get_branch("general")
        provider = runner.provider
    else:
        branch = get_branch(args.branch)
        provider = create_provider(args.provider, base_url=args.base_url)
        runner = branch.create_runner(
            provider=provider,
            workspace=args.workspace,
            auto_approve=args.auto_approve,
            extra_hooks=extra_hooks,
            trace_dir=args.trace_dir,
            max_steps=args.max_steps,
            max_total_tokens=args.max_tokens,
        )

    if args.dry_run:
        runner.dry_run = True
    if args.stream:
        runner.stream_tokens = True

    sinks: list[OutputSink] = []
    if args.output:
        sinks.append(FileOutputSink(args.output, fmt=args.output_format))
    if args.webhook:
        sinks.append(WebhookOutputSink(args.webhook))
    if sinks:
        runner.output_sinks = DeliveryPipeline(sinks)

    if args.serve:
        if ":" in args.serve:
            host, port_str = args.serve.rsplit(":", 1)
            port = int(port_str)
        else:
            host, port = "127.0.0.1", int(args.serve)
        server = HarnessHTTPServer(runner, host=host, port=port, api_key=args.api_key)
        print(f"Serving agent-harness-mini HTTP API at http://{host}:{port} (branch={runner.branch_name})")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.stop()
        return 0

    if args.goal or args.resume_goal:
        goal_store = FileGoalStore(args.goal_store)
        goal_sessions = runner.session_store or FileSessionStore(Path(args.goal_store) / "sessions")
        progress_pipeline = DeliveryPipeline(sinks) if sinks else runner.output_sinks
        verifier = command_verifier(args.verify_cmd, cwd=args.workspace) if args.verify_cmd else None
        if sinks:
            runner.output_sinks = None

        def _on_cycle(st, _res) -> None:
            if not args.quiet:
                print(
                    f"[goal={st.goal_id} cycle={st.cycles_completed} status={st.status} "
                    f"tokens={st.total_tokens} cost=${st.total_cost_usd:.6f}] {st.last_verifier_detail}"
                )

        goal_runner = GoalRunner(
            runner,
            goal_store=goal_store,
            session_store=goal_sessions,
            verifier=verifier,
            progress_sinks=progress_pipeline,
            on_cycle=_on_cycle,
        )
        if args.resume_goal:
            state = goal_runner.resume(
                args.resume_goal,
                approved=True if args.auto_approve else None,
                extra_cycles=args.max_cycles,
            )
        else:
            if not args.prompt:
                parser.error("--goal requires a prompt objective.")
            state = goal_runner.run(
                GoalSpec(
                    objective=args.prompt,
                    max_cycles=args.max_cycles,
                    max_wall_seconds=args.max_wall_seconds,
                    max_cost_usd=args.max_cost,
                    progress_every=args.progress_every,
                )
            )
        print("\n=== Goal Final Output ===")
        print(state.last_output)
        print(
            f"\n[goal_id={state.goal_id} | status={state.status} | cycles={state.cycles_completed} "
            f"| steps={state.total_steps} | tokens={state.total_tokens} | cost=${state.total_cost_usd:.6f}]"
        )
        return 0 if state.status == "achieved" else 1

    session: Session | None = None
    if args.session:
        session_path = Path(args.session)
        session = Session.load(session_path) if session_path.exists() else Session(branch=runner.branch_name, path=session_path)

    def _run_turn(prompt_text: str) -> None:
        streamed = False

        def _on_event(ev) -> None:
            nonlocal streamed
            if args.stream and ev.type == "text_delta":
                if not streamed:
                    print("\n=== Streaming Output ===")
                    streamed = True
                print(ev.data.get("delta", ""), end="", flush=True)

        result = runner.run(prompt_text, session=session, on_event=_on_event if args.stream else None)
        if streamed:
            print()
        else:
            print("\n=== Final Output ===")
            print(result.final_output)
        print(f"\n[run_id={result.run_id} | branch={result.branch} | steps={result.steps} | reason={result.stopped_reason} | tokens={result.usage.total_tokens}]")
        if result.trace_path:
            print(f"[trace={result.trace_path}]")
        for receipt in result.deliveries:
            print(f"[delivery:{receipt.sink_name} ok={receipt.ok} target={receipt.target} detail={receipt.detail}]")

    if args.prompt:
        _run_turn(args.prompt)

    if args.interactive:
        print(f"Interactive mode ({branch.name} | {provider.name}). Type 'exit' or 'quit' to stop.")
        while True:
            try:
                user_line = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_line:
                continue
            if user_line.lower() in {"exit", "quit"}:
                break
            _run_turn(user_line)

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
