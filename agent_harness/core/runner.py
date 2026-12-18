"""Minimal, transparent enterprise agent execution loop with streaming, pause/resume, and budgets."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from typing import Any, Callable, Iterator
from urllib import error as urllib_error
import uuid

from ..providers.base import BaseProvider, ProviderHTTPError
from ..providers.router import CostLedger
from .context import ContextManager
from .hooks import BaseHook, HookDecision, HookManager
from .schema import extract_json, validate_json_schema
from .session import Session
from .storage import FileTraceSink, SessionStore, TraceSink
from .tools import ToolRegistry
from .types import (
    CancelToken,
    Event,
    Message,
    PendingApproval,
    RunContext,
    RunResult,
    ToolCall,
    ToolResult,
    Usage,
)


class AgentRunner:
    """Executes the LLM <-> Tool loop with retries, policy/HITL pause-resume, budgets, and streaming."""

    def __init__(
        self,
        provider: BaseProvider,
        tools: ToolRegistry,
        system_prompt: str,
        *,
        branch_name: str = "general",
        max_steps: int = 10,
        max_retries: int = 2,
        max_context_tokens: int = 12000,
        max_total_tokens: int | None = None,
        max_cost_usd: float | None = None,
        cost_ledger: CostLedger | None = None,
        parallel_tools: bool = True,
        hooks: list[BaseHook] | None = None,
        trace_dir: str | Path | None = "traces",
        trace_sink: TraceSink | None = None,
        session_store: SessionStore | None = None,
        response_schema: dict[str, Any] | None = None,
        max_schema_retries: int = 2,
    ) -> None:
        self.provider = provider
        self.tools = tools
        self.system_prompt = system_prompt
        self.branch_name = branch_name
        self.max_steps = max_steps
        self.max_retries = max_retries
        self.max_context_tokens = max_context_tokens
        self.max_total_tokens = max_total_tokens
        self.max_cost_usd = max_cost_usd
        self.cost_ledger = cost_ledger or CostLedger()
        self.parallel_tools = parallel_tools
        self.hooks = HookManager(hooks)
        self.trace_dir = trace_dir
        self.trace_sink = trace_sink
        self.session_store = session_store
        self.response_schema = response_schema
        self.max_schema_retries = max_schema_retries

    @staticmethod
    def _is_retryable_error(exc: Exception) -> bool:
        if isinstance(exc, ProviderHTTPError):
            return exc.retryable
        return isinstance(exc, (urllib_error.URLError, TimeoutError, ConnectionError))

    def _call_provider_with_retry(self, messages: list[Message]):
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self.provider.generate(messages, self.tools.list_specs())
            except Exception as exc:
                last_err = exc
                if attempt >= self.max_retries or not self._is_retryable_error(exc):
                    raise
                if isinstance(exc, ProviderHTTPError) and exc.retry_after is not None:
                    delay = min(exc.retry_after, 10.0)
                else:
                    delay = 0.2 * (2 ** attempt)
                time.sleep(delay)
        assert last_err is not None
        raise last_err

    def _resolve_trace_sink(self, run_id: str) -> tuple[TraceSink | None, str | None]:
        if self.trace_sink is not None:
            path = self.trace_sink.path_for(run_id) if isinstance(self.trace_sink, FileTraceSink) else None
            return self.trace_sink, path
        if self.trace_dir is not None:
            sink = FileTraceSink(self.trace_dir)
            return sink, sink.path_for(run_id)
        return None, None

    def _effective_system_prompt(self, schema: dict[str, Any] | None) -> str:
        if not schema:
            return self.system_prompt
        schema_json = json.dumps(schema, ensure_ascii=False)
        return (
            f"{self.system_prompt}\n\n"
            f"Final response requirement: reply ONLY with valid JSON matching this schema:\n{schema_json}"
        )

    @staticmethod
    def _copy_messages(messages: list[Message]) -> list[Message]:
        return [
            Message(
                role=m.role,
                content=m.content,
                tool_calls=list(m.tool_calls),
                tool_call_id=m.tool_call_id,
                name=m.name,
            )
            for m in messages
        ]

    def _save_session(self, session: Session | None, context: ContextManager, pending: PendingApproval | None) -> None:
        if session is None:
            return
        session.pending_approval = pending
        session.update(context.messages())
        if self.session_store is not None:
            self.session_store.save(session)

    def _run_tool_calls(
        self,
        *,
        step: int,
        calls: list[ToolCall],
        decisions: list[HookDecision],
        run_ctx: RunContext,
        context: ContextManager,
        sink: TraceSink | None,
        run_id: str,
        cancel_token: CancelToken | None,
    ) -> Iterator[Event | tuple[str, Any]]:
        """Execute tool calls (parallel when all are read-only and allowed), yielding Events and final status."""
        if cancel_token is not None and cancel_token.cancelled:
            yield ("cancelled", None)
            return

        # Check if any call in the batch triggers approval pause before running
        first_approval_idx = next((i for i, d in enumerate(decisions) if d.action == "require_approval"), None)
        can_parallel = (
            self.parallel_tools
            and first_approval_idx is None
            and len(calls) > 1
            and all((spec := self.tools.get(c.name)) is not None and not spec.dangerous for c in calls)
        )

        if can_parallel:
            for call in calls:
                yield Event(type="tool_start", step=step, data={"name": call.name, "arguments": call.arguments})

            results_by_idx: dict[int, ToolResult] = {}
            allowed_indices = [idx for idx, dec in enumerate(decisions) if dec.allow]
            if allowed_indices:
                with ThreadPoolExecutor(max_workers=min(4, len(allowed_indices))) as pool:
                    future_map = {
                        idx: pool.submit(self.tools.execute, calls[idx], context=run_ctx)
                        for idx in allowed_indices
                    }
                    for idx, future in future_map.items():
                        results_by_idx[idx] = future.result()

            for idx, call in enumerate(calls):
                dec = decisions[idx]
                res = (
                    ToolResult(
                        tool_call_id=call.id,
                        name=call.name,
                        output=f"Blocked by guardrail: {dec.reason}",
                        ok=False,
                        blocked=True,
                    )
                    if not dec.allow
                    else results_by_idx[idx]
                )
                self.hooks.run_after_tool(step, res)
                if sink:
                    sink.emit(
                        run_id,
                        "tool_result",
                        {
                            "step": step,
                            "tool_call_id": res.tool_call_id,
                            "name": res.name,
                            "ok": res.ok,
                            "blocked": res.blocked,
                            "duration_ms": res.duration_ms,
                            "output": res.output,
                        },
                    )
                yield Event(
                    type="tool_end",
                    step=step,
                    data={"name": res.name, "ok": res.ok, "blocked": res.blocked, "duration_ms": res.duration_ms},
                )
                context.add(Message(role="tool", content=res.output, tool_call_id=call.id, name=call.name))
            yield ("ok", None)
            return

        # Sequential execution (supports mid-batch approval pause and cancellation)
        for idx, (call, dec) in enumerate(zip(calls, decisions)):
            if cancel_token is not None and cancel_token.cancelled:
                yield ("cancelled", None)
                return
            if dec.action == "require_approval":
                yield ("approval", (idx, dec.reason))
                return

            yield Event(type="tool_start", step=step, data={"name": call.name, "arguments": call.arguments})
            if not dec.allow:
                res = ToolResult(
                    tool_call_id=call.id,
                    name=call.name,
                    output=f"Blocked by guardrail: {dec.reason}",
                    ok=False,
                    blocked=True,
                )
            else:
                res = self.tools.execute(call, context=run_ctx)

            self.hooks.run_after_tool(step, res)
            if sink:
                sink.emit(
                    run_id,
                    "tool_result",
                    {
                        "step": step,
                        "tool_call_id": res.tool_call_id,
                        "name": res.name,
                        "ok": res.ok,
                        "blocked": res.blocked,
                        "duration_ms": res.duration_ms,
                        "output": res.output,
                    },
                )
            yield Event(
                type="tool_end",
                step=step,
                data={"name": res.name, "ok": res.ok, "blocked": res.blocked, "duration_ms": res.duration_ms},
            )
            context.add(Message(role="tool", content=res.output, tool_call_id=call.id, name=call.name))

        yield ("ok", None)

    def _execute_loop(
        self,
        *,
        run_id: str,
        context: ContextManager,
        run_ctx: RunContext,
        session: Session | None,
        cancel_token: CancelToken | None,
        active_schema: dict[str, Any] | None,
        sink: TraceSink | None,
        trace_path: str | None,
        start_step: int = 1,
        pending_resume: tuple[PendingApproval, bool, str] | None = None,
    ) -> Iterator[Event]:
        total_usage = Usage()
        total_cost_usd = 0.0
        recent_signatures: list[str] = []
        final_output = ""
        parsed_output: Any = None
        pending_approval: PendingApproval | None = None
        stopped_reason = "max_steps"
        steps_taken = max(0, start_step - 1)
        schema_retries = 0

        # Handle resumed pending approval before entering next LLM step
        should_continue_loop = True
        if pending_resume is not None:
            pending, approved, note = pending_resume
            steps_taken = pending.step
            target_call = pending.tool_calls[pending.call_index]
            remaining_calls = pending.tool_calls[pending.call_index + 1 :]

            # Construct decisions: index 0 is the approved/denied target call; remaining run through hooks
            decisions: list[HookDecision] = [
                HookDecision(allow=True)
                if approved
                else HookDecision(allow=False, action="deny", reason=note or f"Approval denied for '{target_call.name}'.")
            ]
            for rem_call in remaining_calls:
                decisions.append(self.hooks.run_before_tool(pending.step, rem_call, self.tools.get(rem_call.name)))

            batch_calls = [target_call, *remaining_calls]
            batch_status = ("ok", None)
            for item in self._run_tool_calls(
                step=pending.step,
                calls=batch_calls,
                decisions=decisions,
                run_ctx=run_ctx,
                context=context,
                sink=sink,
                run_id=run_id,
                cancel_token=cancel_token,
            ):
                if isinstance(item, Event):
                    yield item
                else:
                    batch_status = item

            if batch_status[0] == "cancelled":
                stopped_reason = "cancelled"
                final_output = cancel_token.reason if cancel_token else "cancelled"
                if sink:
                    sink.emit(run_id, "cancelled", {"step": pending.step, "reason": final_output})
                yield Event(type="cancelled", step=pending.step, data={"reason": final_output})
                should_continue_loop = False
            elif batch_status[0] == "approval":
                rel_idx, reason = batch_status[1]
                abs_idx = pending.call_index + rel_idx
                pending_approval = PendingApproval(
                    step=pending.step,
                    tool_calls=list(pending.tool_calls),
                    call_index=abs_idx,
                    reason=reason,
                )
                stopped_reason = "waiting_approval"
                final_output = reason
                if sink:
                    sink.emit(run_id, "approval_required", {"step": pending.step, "call_index": abs_idx, "reason": reason})
                yield Event(
                    type="approval_required",
                    step=pending.step,
                    data={"tool": pending.tool_calls[abs_idx].name, "reason": reason, "pending_approval": pending_approval},
                )
                should_continue_loop = False

        if should_continue_loop:
            for step in range(start_step, self.max_steps + 1):
                if cancel_token is not None and cancel_token.cancelled:
                    stopped_reason = "cancelled"
                    final_output = cancel_token.reason
                    if sink:
                        sink.emit(run_id, "cancelled", {"step": step, "reason": final_output})
                    yield Event(type="cancelled", step=step, data={"reason": final_output})
                    break

                steps_taken = step
                outgoing_msgs = self._copy_messages(context.messages())
                self.hooks.run_before_llm(step, outgoing_msgs)

                try:
                    response = self._call_provider_with_retry(outgoing_msgs)
                except Exception as exc:
                    stopped_reason = "error"
                    final_output = f"Provider error: {type(exc).__name__}: {exc}"
                    if sink:
                        sink.emit(run_id, "error", {"step": step, "error": final_output})
                    yield Event(type="error", step=step, data={"error": final_output})
                    break

                active_provider_name = getattr(self.provider, "last_used_provider", None) or self.provider.name
                total_usage.add(response.usage)
                total_cost_usd += self.cost_ledger.estimate_cost(active_provider_name, response.usage)
                self.hooks.run_after_llm(step, response)

                if sink:
                    sink.emit(
                        run_id,
                        "llm_response",
                        {
                            "step": step,
                            "provider": active_provider_name,
                            "content": response.content,
                            "tool_calls": [
                                {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                                for tc in response.tool_calls
                            ],
                            "usage": {
                                "prompt_tokens": response.usage.prompt_tokens,
                                "completion_tokens": response.usage.completion_tokens,
                                "total_tokens": response.usage.total_tokens,
                            },
                            "cost_usd": total_cost_usd,
                        },
                    )
                yield Event(
                    type="llm_response",
                    step=step,
                    data={
                        "content": response.content,
                        "tool_calls": [tc.name for tc in response.tool_calls],
                        "total_tokens": total_usage.total_tokens,
                        "cost_usd": total_cost_usd,
                        "provider": active_provider_name,
                    },
                )

                if self.max_total_tokens is not None and total_usage.total_tokens > self.max_total_tokens:
                    stopped_reason = "budget_exceeded"
                    final_output = (
                        response.content
                        or f"Stopped early: token budget exceeded ({total_usage.total_tokens} > {self.max_total_tokens})."
                    )
                    if sink:
                        sink.emit(
                            run_id,
                            "budget_exceeded",
                            {
                                "step": step,
                                "total_tokens": total_usage.total_tokens,
                                "max_total_tokens": self.max_total_tokens,
                            },
                        )
                    yield Event(
                        type="budget_exceeded",
                        step=step,
                        data={"total_tokens": total_usage.total_tokens, "max_total_tokens": self.max_total_tokens},
                    )
                    break

                if self.max_cost_usd is not None and total_cost_usd > self.max_cost_usd:
                    stopped_reason = "budget_exceeded"
                    final_output = (
                        response.content
                        or f"Stopped early: cost budget exceeded (${total_cost_usd:.6f} > ${self.max_cost_usd:.6f})."
                    )
                    if sink:
                        sink.emit(
                            run_id,
                            "budget_exceeded",
                            {"step": step, "cost_usd": total_cost_usd, "max_cost_usd": self.max_cost_usd},
                        )
                    yield Event(
                        type="budget_exceeded",
                        step=step,
                        data={"cost_usd": total_cost_usd, "max_cost_usd": self.max_cost_usd},
                    )
                    break

                context.add(
                    Message(
                        role="assistant",
                        content=response.content,
                        tool_calls=response.tool_calls,
                    )
                )

                if not response.tool_calls:
                    if active_schema is not None:
                        try:
                            candidate = extract_json(response.content)
                            schema_errors = validate_json_schema(candidate, active_schema)
                        except ValueError as exc:
                            candidate = None
                            schema_errors = [str(exc)]

                        if schema_errors:
                            if schema_retries < self.max_schema_retries and step < self.max_steps:
                                schema_retries += 1
                                err_summary = "; ".join(schema_errors)
                                yield Event(
                                    type="schema_retry",
                                    step=step,
                                    data={"errors": schema_errors, "attempt": schema_retries},
                                )
                                context.add(
                                    Message(
                                        role="user",
                                        content=(
                                            "Your previous response did not match the required JSON schema. "
                                            f"Errors: {err_summary}. Reply ONLY with corrected valid JSON."
                                        ),
                                    )
                                )
                                continue
                            stopped_reason = "error"
                            final_output = f"Structured output validation failed: {'; '.join(schema_errors)}"
                            if sink:
                                sink.emit(run_id, "error", {"step": step, "error": final_output})
                            yield Event(type="error", step=step, data={"error": final_output})
                            break

                        parsed_output = candidate

                    final_output = response.content
                    stopped_reason = "completed"
                    break

                # Loop detection: consecutive identical calls (A, A) or 2-step oscillation (A, B, A, B)
                sig = json.dumps(
                    [(tc.name, tc.arguments) for tc in response.tool_calls],
                    sort_keys=True,
                    ensure_ascii=False,
                )
                recent_signatures.append(sig)
                consec_repeat = len(recent_signatures) >= 2 and recent_signatures[-1] == recent_signatures[-2]
                oscillation = (
                    len(recent_signatures) >= 4
                    and recent_signatures[-1] == recent_signatures[-3]
                    and recent_signatures[-2] == recent_signatures[-4]
                )
                if consec_repeat or oscillation:
                    stopped_reason = "loop_detected"
                    kind = "oscillating" if oscillation and not consec_repeat else "repeated identical"
                    final_output = (
                        response.content
                        or f"Stopped early: {kind} tool call detected ({response.tool_calls[0].name})."
                    )
                    if sink:
                        sink.emit(run_id, "loop_detected", {"step": step, "signature": sig, "kind": kind})
                    yield Event(type="loop_detected", step=step, data={"kind": kind, "tool": response.tool_calls[0].name})
                    break

                decisions = [
                    self.hooks.run_before_tool(step, call, self.tools.get(call.name))
                    for call in response.tool_calls
                ]
                batch_status = ("ok", None)
                for item in self._run_tool_calls(
                    step=step,
                    calls=response.tool_calls,
                    decisions=decisions,
                    run_ctx=run_ctx,
                    context=context,
                    sink=sink,
                    run_id=run_id,
                    cancel_token=cancel_token,
                ):
                    if isinstance(item, Event):
                        yield item
                    else:
                        batch_status = item

                if batch_status[0] == "cancelled":
                    stopped_reason = "cancelled"
                    final_output = cancel_token.reason if cancel_token else "cancelled"
                    if sink:
                        sink.emit(run_id, "cancelled", {"step": step, "reason": final_output})
                    yield Event(type="cancelled", step=step, data={"reason": final_output})
                    break
                if batch_status[0] == "approval":
                    call_idx, reason = batch_status[1]
                    pending_approval = PendingApproval(
                        step=step,
                        tool_calls=list(response.tool_calls),
                        call_index=call_idx,
                        reason=reason,
                    )
                    stopped_reason = "waiting_approval"
                    final_output = reason
                    if sink:
                        sink.emit(run_id, "approval_required", {"step": step, "call_index": call_idx, "reason": reason})
                    yield Event(
                        type="approval_required",
                        step=step,
                        data={"tool": response.tool_calls[call_idx].name, "reason": reason, "pending_approval": pending_approval},
                    )
                    break

        self._save_session(session, context, pending_approval)

        if sink:
            sink.emit(
                run_id,
                "run_end",
                {
                    "run_id": run_id,
                    "steps": steps_taken,
                    "stopped_reason": stopped_reason,
                    "total_tokens": total_usage.total_tokens,
                    "cost_usd": total_cost_usd,
                    "final_output": final_output,
                },
            )

        result = RunResult(
            run_id=run_id,
            branch=self.branch_name,
            provider=self.provider.name,
            final_output=final_output,
            steps=steps_taken,
            stopped_reason=stopped_reason,
            usage=total_usage,
            messages=context.messages(),
            trace_path=trace_path,
            cost_usd=total_cost_usd,
            parsed_output=parsed_output,
            pending_approval=pending_approval,
            context=run_ctx,
        )
        yield Event(
            type="run_end",
            step=steps_taken,
            data={
                "run_id": run_id,
                "stopped_reason": stopped_reason,
                "total_tokens": total_usage.total_tokens,
                "cost_usd": total_cost_usd,
                "result": result,
            },
        )

    def run_stream(
        self,
        user_prompt: str,
        *,
        session: Session | None = None,
        context: RunContext | None = None,
        cancel_token: CancelToken | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> Iterator[Event]:
        run_id = f"{self.branch_name}_{uuid.uuid4().hex[:8]}"
        run_ctx = context or RunContext(tenant_id=session.tenant_id if session else "default")
        self.hooks.bind_context(run_ctx)

        active_schema = response_schema if response_schema is not None else self.response_schema
        context_mgr = ContextManager(
            self._effective_system_prompt(active_schema),
            max_tokens=self.max_context_tokens,
            initial_messages=session.history() if session is not None else None,
        )
        context_mgr.add(Message(role="user", content=user_prompt))

        sink, trace_path = self._resolve_trace_sink(run_id)
        if sink:
            sink.emit(
                run_id,
                "run_start",
                {
                    "run_id": run_id,
                    "branch": self.branch_name,
                    "provider": self.provider.name,
                    "tenant_id": run_ctx.tenant_id,
                    "user_id": run_ctx.user_id,
                    "trace_id": run_ctx.trace_id,
                    "user_prompt": user_prompt,
                    "tools": self.tools.names(),
                },
            )
        yield Event(
            type="run_start",
            step=0,
            data={
                "run_id": run_id,
                "branch": self.branch_name,
                "provider": self.provider.name,
                "tenant_id": run_ctx.tenant_id,
                "trace_id": run_ctx.trace_id,
            },
        )

        yield from self._execute_loop(
            run_id=run_id,
            context=context_mgr,
            run_ctx=run_ctx,
            session=session,
            cancel_token=cancel_token,
            active_schema=active_schema,
            sink=sink,
            trace_path=trace_path,
            start_step=1,
        )

    def resume_stream(
        self,
        session: Session,
        *,
        approved: bool,
        approver_note: str = "",
        context: RunContext | None = None,
        cancel_token: CancelToken | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> Iterator[Event]:
        if session.pending_approval is None:
            raise ValueError("Session has no pending approval to resume.")

        pending = session.pending_approval
        session.pending_approval = None

        run_id = f"{self.branch_name}_{uuid.uuid4().hex[:8]}"
        run_ctx = context or RunContext(tenant_id=session.tenant_id)
        self.hooks.bind_context(run_ctx)

        active_schema = response_schema if response_schema is not None else self.response_schema
        context_mgr = ContextManager(
            self._effective_system_prompt(active_schema),
            max_tokens=self.max_context_tokens,
            initial_messages=session.history(),
        )

        sink, trace_path = self._resolve_trace_sink(run_id)
        if sink:
            sink.emit(
                run_id,
                "run_resume",
                {
                    "run_id": run_id,
                    "session_id": session.session_id,
                    "approved": approved,
                    "note": approver_note,
                    "tenant_id": run_ctx.tenant_id,
                    "trace_id": run_ctx.trace_id,
                },
            )
        yield Event(
            type="run_start",
            step=pending.step,
            data={"run_id": run_id, "resumed": True, "approved": approved, "session_id": session.session_id},
        )

        yield from self._execute_loop(
            run_id=run_id,
            context=context_mgr,
            run_ctx=run_ctx,
            session=session,
            cancel_token=cancel_token,
            active_schema=active_schema,
            sink=sink,
            trace_path=trace_path,
            start_step=pending.step + 1,
            pending_resume=(pending, approved, approver_note),
        )

    def run(
        self,
        user_prompt: str,
        *,
        session: Session | None = None,
        on_event: Callable[[Event], None] | None = None,
        context: RunContext | None = None,
        cancel_token: CancelToken | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> RunResult:
        final_result: RunResult | None = None
        for event in self.run_stream(
            user_prompt,
            session=session,
            context=context,
            cancel_token=cancel_token,
            response_schema=response_schema,
        ):
            if on_event is not None:
                on_event(event)
            if event.type == "run_end" and "result" in event.data:
                final_result = event.data["result"]
        assert final_result is not None
        return final_result

    def resume(
        self,
        session: Session,
        *,
        approved: bool,
        approver_note: str = "",
        on_event: Callable[[Event], None] | None = None,
        context: RunContext | None = None,
        cancel_token: CancelToken | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> RunResult:
        final_result: RunResult | None = None
        for event in self.resume_stream(
            session,
            approved=approved,
            approver_note=approver_note,
            context=context,
            cancel_token=cancel_token,
            response_schema=response_schema,
        ):
            if on_event is not None:
                on_event(event)
            if event.type == "run_end" and "result" in event.data:
                final_result = event.data["result"]
        assert final_result is not None
        return final_result
