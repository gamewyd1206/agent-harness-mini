"""Minimal, transparent enterprise agent execution loop with streaming, async, pause/resume, and delivery."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import contextvars
import json
from pathlib import Path
import threading
import time
from typing import Any, AsyncIterator, Callable, Iterator
from urllib import error as urllib_error
import uuid

from ..providers.base import BaseProvider, ProviderHTTPError
from ..providers.router import CostLedger
from .context import ContextManager
from .delivery import DeliveryPipeline, DeliveryRoute, OutputSink
from .hooks import BaseHook, HookDecision, HookManager
from .quota import QuotaManager
from .schema import extract_json, validate_json_schema
from .session import Session
from .storage import FileTraceSink, SessionStore, TraceSink
from .tools import ToolRegistry
from .types import (
    Attachment,
    CancelToken,
    Event,
    Message,
    ModelResponse,
    PendingApproval,
    RunContext,
    RunResult,
    ToolCall,
    ToolResult,
    Usage,
    reset_current_context,
    set_current_context,
)


class AgentRunner:
    """Executes the LLM <-> Tool loop with retries, policy/HITL pause-resume, budgets, streaming, and delivery."""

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
        output_sinks: DeliveryPipeline | list[OutputSink | DeliveryRoute] | None = None,
        compactor: Callable[[list[Message]], str] | None = None,
        quota_manager: QuotaManager | None = None,
        response_schema: dict[str, Any] | None = None,
        max_schema_retries: int = 2,
        dry_run: bool = False,
        stream_tokens: bool = False,
        dedupe_tool_calls: bool = True,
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
        self.output_sinks = (
            output_sinks if isinstance(output_sinks, DeliveryPipeline) else (DeliveryPipeline(output_sinks) if output_sinks is not None else None)
        )
        self.compactor = compactor
        self.quota_manager = quota_manager
        self.response_schema = response_schema
        self.max_schema_retries = max_schema_retries
        self.dry_run = dry_run
        self.stream_tokens = stream_tokens
        self.dedupe_tool_calls = dedupe_tool_calls

    @staticmethod
    def _is_retryable_error(exc: Exception) -> bool:
        if isinstance(exc, ProviderHTTPError):
            return exc.retryable
        return isinstance(exc, (urllib_error.URLError, TimeoutError, ConnectionError))

    def _call_provider(
        self, messages: list[Message], step: int, stream_tokens: bool, out_response: list[ModelResponse]
    ) -> Iterator[Event]:
        specs = self.tools.list_specs()
        for attempt in range(self.max_retries + 1):
            emitted_delta = False
            try:
                if not stream_tokens:
                    out_response.append(self.provider.generate(messages, specs))
                    return
                final_resp: ModelResponse | None = None
                for item in self.provider.generate_stream(messages, specs):
                    if isinstance(item, str):
                        emitted_delta = True
                        yield Event(type="text_delta", step=step, data={"delta": item})
                    else:
                        final_resp = item
                out_response.append(final_resp or ModelResponse())
                return
            except Exception as exc:
                if emitted_delta or attempt >= self.max_retries or not self._is_retryable_error(exc):
                    raise
                delay = min(exc.retry_after, 10.0) if isinstance(exc, ProviderHTTPError) and exc.retry_after is not None else 0.2 * (2 ** attempt)
                time.sleep(delay)

    def _resolve_trace_sink(self, run_id: str) -> tuple[TraceSink | None, str | None]:
        if self.trace_sink is not None:
            path = self.trace_sink.path_for(run_id) if isinstance(self.trace_sink, FileTraceSink) else None
            return self.trace_sink, path
        if self.trace_dir is not None:
            sink = FileTraceSink(self.trace_dir)
            return sink, sink.path_for(run_id)
        return None, None

    def _sanitize_trace(self, payload: dict[str, Any]) -> dict[str, Any]:
        cleaned = payload
        for hook in self.hooks.hooks:
            sanitizer = getattr(hook, "sanitize_payload", None)
            if callable(sanitizer):
                cleaned = sanitizer(cleaned)
        return cleaned

    def _emit(
        self,
        sink: TraceSink | None,
        _run_id: str,
        _event_type: str,
        _step: int,
        _trace_data: dict[str, Any] | None = None,
        /,
        **ev_data: Any,
    ) -> Event:
        if sink is not None:
            raw_payload = _trace_data if _trace_data is not None else {"step": _step, **ev_data}
            sink.emit(_run_id, _event_type, self._sanitize_trace(raw_payload))
        return Event(type=_event_type, step=_step, data=ev_data)

    def _finalize_tool(
        self, step: int, call: ToolCall, res: ToolResult, sink: TraceSink | None, run_id: str, context: ContextManager, seen: dict[str, ToolResult]
    ) -> Event:
        if self.dedupe_tool_calls and call.id and not res.blocked:
            seen[call.id] = res
        self.hooks.run_after_tool(step, res)
        if sink is not None:
            sink.emit(
                run_id,
                "tool_result",
                self._sanitize_trace(
                    {"step": step, "tool_call_id": res.tool_call_id, "name": res.name, "ok": res.ok, "blocked": res.blocked, "duration_ms": res.duration_ms, "output": res.output}
                ),
            )
        context.add(Message(role="tool", content=res.output, tool_call_id=call.id, name=call.name))
        return Event(type="tool_end", step=step, data={"name": res.name, "ok": res.ok, "blocked": res.blocked, "duration_ms": res.duration_ms})

    def _run_tool_calls(
        self,
        step: int,
        calls: list[ToolCall],
        decisions: list[HookDecision],
        run_ctx: RunContext,
        context: ContextManager,
        sink: TraceSink | None,
        run_id: str,
        cancel_token: CancelToken | None,
        dry_run: bool,
        seen: dict[str, ToolResult],
    ) -> Iterator[Event | tuple[str, Any]]:
        if cancel_token is not None and cancel_token.cancelled:
            yield ("cancelled", None)
            return

        def _exec(c: ToolCall) -> ToolResult:
            if self.dedupe_tool_calls and c.id and c.id in seen:
                return seen[c.id]
            return self.tools.execute(c, context=run_ctx, dry_run=dry_run)

        def _blocked(c: ToolCall, dec: HookDecision) -> ToolResult:
            return ToolResult(tool_call_id=c.id, name=c.name, output=f"Blocked by guardrail: {dec.reason}", ok=False, blocked=True)

        first_approval = next((i for i, d in enumerate(decisions) if d.action == "require_approval"), None)
        can_parallel = (
            self.parallel_tools
            and first_approval is None
            and len(calls) > 1
            and all((spec := self.tools.get(c.name)) is not None and not spec.dangerous for c in calls)
        )

        if can_parallel:
            for call in calls:
                yield Event(type="tool_start", step=step, data={"name": call.name, "arguments": call.arguments})
            allowed = [i for i, d in enumerate(decisions) if d.allow]
            results_by_idx: dict[int, ToolResult] = {}
            if allowed:
                with ThreadPoolExecutor(max_workers=min(4, len(allowed))) as pool:
                    futs = {i: pool.submit(contextvars.copy_context().run, _exec, calls[i]) for i in allowed}
                    results_by_idx = {i: fut.result() for i, fut in futs.items()}
            for i, call in enumerate(calls):
                res = results_by_idx[i] if decisions[i].allow else _blocked(call, decisions[i])
                yield self._finalize_tool(step, call, res, sink, run_id, context, seen)
            yield ("ok", None)
            return

        for idx, (call, dec) in enumerate(zip(calls, decisions)):
            if cancel_token is not None and cancel_token.cancelled:
                yield ("cancelled", None)
                return
            if dec.action == "require_approval":
                yield ("approval", (idx, dec.reason))
                return
            yield Event(type="tool_start", step=step, data={"name": call.name, "arguments": call.arguments})
            res = _exec(call) if dec.allow else _blocked(call, dec)
            yield self._finalize_tool(step, call, res, sink, run_id, context, seen)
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
        dry_run: bool,
        stream_tokens: bool,
        start_step: int = 1,
        pending_resume: tuple[PendingApproval, bool, str] | None = None,
    ) -> Iterator[Event]:
        total_usage = Usage()
        total_cost_usd = 0.0
        recent_sigs: list[str] = []
        final_output, parsed_output, pending_approval = "", None, None
        stopped_reason, steps_taken, schema_retries = "max_steps", max(0, start_step - 1), 0
        last_finish_reason, truncated = "", False

        seen: dict[str, ToolResult] = {
            m.tool_call_id: ToolResult(tool_call_id=m.tool_call_id, name=m.name or "", output=m.content, ok=True)
            for m in context.messages()
            if m.role == "tool" and m.tool_call_id
        }

        def _handle_batch(step: int, calls: list[ToolCall], decisions: list[HookDecision], offset: int = 0) -> Iterator[Event | str]:
            nonlocal stopped_reason, final_output, pending_approval
            status: tuple[str, Any] = ("ok", None)
            for item in self._run_tool_calls(step, calls, decisions, run_ctx, context, sink, run_id, cancel_token, dry_run, seen):
                if isinstance(item, Event):
                    yield item
                else:
                    status = item
            if status[0] == "cancelled":
                stopped_reason = "cancelled"
                final_output = cancel_token.reason if cancel_token else "cancelled"
                yield self._emit(sink, run_id, "cancelled", step, reason=final_output)
                yield "stop"
            elif status[0] == "approval":
                rel_idx, reason = status[1]
                abs_idx = offset + rel_idx
                all_calls = pending_resume[0].tool_calls if (pending_resume and offset) else calls
                pending_approval = PendingApproval(step=step, tool_calls=list(all_calls), call_index=abs_idx, reason=reason)
                stopped_reason, final_output = "waiting_approval", reason
                yield self._emit(
                    sink,
                    run_id,
                    "approval_required",
                    step,
                    {"step": step, "call_index": abs_idx, "reason": reason},
                    tool=all_calls[abs_idx].name,
                    reason=reason,
                    pending_approval=pending_approval,
                )
                yield "stop"
            else:
                yield "continue"

        should_loop = True
        if pending_resume is not None:
            pending, approved, note = pending_resume
            steps_taken = pending.step
            target = pending.tool_calls[pending.call_index]
            rem = pending.tool_calls[pending.call_index + 1 :]
            decisions = [
                HookDecision(allow=True) if approved else HookDecision(allow=False, action="deny", reason=note or f"Approval denied for '{target.name}'.")
            ] + [self.hooks.run_before_tool(pending.step, c, self.tools.get(c.name)) for c in rem]
            for item in _handle_batch(pending.step, [target, *rem], decisions, offset=pending.call_index):
                if isinstance(item, Event):
                    yield item
                elif item == "stop":
                    should_loop = False

        if should_loop:
            for step in range(start_step, self.max_steps + 1):
                if cancel_token is not None and cancel_token.cancelled:
                    stopped_reason, final_output = "cancelled", cancel_token.reason
                    yield self._emit(sink, run_id, "cancelled", step, reason=final_output)
                    break

                steps_taken = step
                outgoing = [
                    Message(
                        role=m.role,
                        content=m.content,
                        tool_calls=list(m.tool_calls),
                        tool_call_id=m.tool_call_id,
                        name=m.name,
                        attachments=list(m.attachments),
                    )
                    for m in context.messages()
                ]
                self.hooks.run_before_llm(step, outgoing)

                resp_box: list[ModelResponse] = []
                try:
                    yield from self._call_provider(outgoing, step, stream_tokens, resp_box)
                    response = resp_box[0]
                except Exception as exc:
                    stopped_reason, final_output = "error", f"Provider error: {type(exc).__name__}: {exc}"
                    yield self._emit(sink, run_id, "error", step, error=final_output)
                    break

                active_provider = getattr(self.provider, "last_used_provider", None) or self.provider.name
                last_finish_reason = str(response.finish_reason or "")
                truncated = last_finish_reason.lower() in {"length", "max_tokens"}
                total_usage.add(response.usage)
                total_cost_usd += self.cost_ledger.estimate_cost(active_provider, response.usage)
                self.hooks.run_after_llm(step, response)

                yield self._emit(
                    sink,
                    run_id,
                    "llm_response",
                    step,
                    {
                        "step": step,
                        "provider": active_provider,
                        "content": response.content,
                        "tool_calls": [{"id": tc.id, "name": tc.name, "arguments": tc.arguments} for tc in response.tool_calls],
                        "usage": {"prompt_tokens": response.usage.prompt_tokens, "completion_tokens": response.usage.completion_tokens, "total_tokens": response.usage.total_tokens},
                        "cost_usd": total_cost_usd,
                    },
                    content=response.content,
                    tool_calls=[tc.name for tc in response.tool_calls],
                    total_tokens=total_usage.total_tokens,
                    cost_usd=total_cost_usd,
                    provider=active_provider,
                )

                if self.max_total_tokens is not None and total_usage.total_tokens > self.max_total_tokens:
                    stopped_reason = "budget_exceeded"
                    final_output = response.content or f"Stopped early: token budget exceeded ({total_usage.total_tokens} > {self.max_total_tokens})."
                    yield self._emit(sink, run_id, "budget_exceeded", step, total_tokens=total_usage.total_tokens, max_total_tokens=self.max_total_tokens)
                    break

                if self.max_cost_usd is not None and total_cost_usd > self.max_cost_usd:
                    stopped_reason = "budget_exceeded"
                    final_output = response.content or f"Stopped early: cost budget exceeded (${total_cost_usd:.6f} > ${self.max_cost_usd:.6f})."
                    yield self._emit(sink, run_id, "budget_exceeded", step, cost_usd=total_cost_usd, max_cost_usd=self.max_cost_usd)
                    break

                context.add(Message(role="assistant", content=response.content, tool_calls=response.tool_calls))

                if not response.tool_calls:
                    if active_schema is not None:
                        try:
                            candidate = extract_json(response.content)
                            schema_errors = validate_json_schema(candidate, active_schema)
                        except ValueError as exc:
                            candidate, schema_errors = None, [str(exc)]
                        if schema_errors:
                            if schema_retries < self.max_schema_retries and step < self.max_steps:
                                schema_retries += 1
                                yield Event(type="schema_retry", step=step, data={"errors": schema_errors, "attempt": schema_retries})
                                context.add(Message(role="user", content=f"Your previous response did not match the required JSON schema. Errors: {'; '.join(schema_errors)}. Reply ONLY with corrected valid JSON."))
                                continue
                            stopped_reason, final_output = "error", f"Structured output validation failed: {'; '.join(schema_errors)}"
                            yield self._emit(sink, run_id, "error", step, error=final_output)
                            break
                        parsed_output = candidate
                    final_output, stopped_reason = response.content, "completed"
                    break

                sig = json.dumps([(tc.name, tc.arguments) for tc in response.tool_calls], sort_keys=True, ensure_ascii=False)
                recent_sigs.append(sig)
                consec = len(recent_sigs) >= 2 and recent_sigs[-1] == recent_sigs[-2]
                osc = len(recent_sigs) >= 4 and recent_sigs[-1] == recent_sigs[-3] and recent_sigs[-2] == recent_sigs[-4]
                if consec or osc:
                    stopped_reason = "loop_detected"
                    kind = "oscillating" if osc and not consec else "repeated identical"
                    final_output = response.content or f"Stopped early: {kind} tool call detected ({response.tool_calls[0].name})."
                    yield self._emit(sink, run_id, "loop_detected", step, {"step": step, "signature": sig, "kind": kind}, kind=kind, tool=response.tool_calls[0].name)
                    break

                decisions = [self.hooks.run_before_tool(step, c, self.tools.get(c.name)) for c in response.tool_calls]
                halt = False
                for item in _handle_batch(step, response.tool_calls, decisions):
                    if isinstance(item, Event):
                        yield item
                    elif item == "stop":
                        halt = True
                if halt:
                    break

        if session is not None:
            session.pending_approval = pending_approval
            session.update(context.messages())
            if self.session_store is not None:
                self.session_store.save(session)

        if self.quota_manager is not None:
            self.quota_manager.record_usage(run_ctx.tenant_id, total_usage.total_tokens, total_cost_usd)

        result = RunResult(
            run_id=run_id, branch=self.branch_name, provider=self.provider.name, final_output=final_output,
            steps=steps_taken, stopped_reason=stopped_reason, usage=total_usage, messages=context.messages(),
            trace_path=trace_path, cost_usd=total_cost_usd, parsed_output=parsed_output,
            pending_approval=pending_approval, context=run_ctx,
            finish_reason=last_finish_reason, truncated=truncated,
        )

        if self.output_sinks is not None:
            receipts = self.output_sinks.deliver(result)
            result.deliveries = receipts
            summary = [{"sink": r.sink_name, "ok": r.ok, "skipped": r.skipped, "target": r.target, "detail": r.detail} for r in receipts]
            yield self._emit(sink, run_id, "delivery", steps_taken, {"receipts": summary}, receipts=receipts)

        yield self._emit(
            sink,
            run_id,
            "run_end",
            steps_taken,
            {
                "run_id": run_id,
                "steps": steps_taken,
                "stopped_reason": stopped_reason,
                "finish_reason": last_finish_reason,
                "truncated": truncated,
                "total_tokens": total_usage.total_tokens,
                "cost_usd": total_cost_usd,
                "final_output": final_output,
            },
            run_id=run_id,
            stopped_reason=stopped_reason,
            finish_reason=last_finish_reason,
            truncated=truncated,
            total_tokens=total_usage.total_tokens,
            cost_usd=total_cost_usd,
            result=result,
        )

    def _start_stream(
        self,
        *,
        user_prompt: str | None = None,
        attachments: list[Attachment] | None = None,
        session: Session | None = None,
        context: RunContext | None = None,
        cancel_token: CancelToken | None = None,
        response_schema: dict[str, Any] | None = None,
        dry_run: bool | None = None,
        stream_tokens: bool | None = None,
        pending_resume: tuple[PendingApproval, bool, str] | None = None,
    ) -> Iterator[Event]:
        run_id = f"{self.branch_name}_{uuid.uuid4().hex[:8]}"
        run_ctx = context or RunContext(tenant_id=session.tenant_id if session else "default")
        ctx_token = set_current_context(run_ctx)
        try:
            self.hooks.bind_context(run_ctx)

            active_schema = response_schema if response_schema is not None else self.response_schema
            sys_prompt = (
                self.system_prompt
                if not active_schema
                else f"{self.system_prompt}\n\nFinal response requirement: reply ONLY with valid JSON matching this schema:\n{json.dumps(active_schema, ensure_ascii=False)}"
            )
            context_mgr = ContextManager(
                sys_prompt, max_tokens=self.max_context_tokens, initial_messages=session.history() if session is not None else None, compactor=self.compactor
            )
            if user_prompt is not None:
                context_mgr.add(Message(role="user", content=user_prompt, attachments=list(attachments or [])))

            sink, trace_path = self._resolve_trace_sink(run_id)
            if pending_resume is None and self.quota_manager is not None:
                allowed, quota_reason = self.quota_manager.check_and_acquire(run_ctx.tenant_id)
                if not allowed:
                    yield self._emit(sink, run_id, "quota_exceeded", 0, tenant_id=run_ctx.tenant_id, reason=quota_reason)
                    result = RunResult(
                        run_id=run_id, branch=self.branch_name, provider=self.provider.name,
                        final_output=quota_reason, steps=0, stopped_reason="quota_exceeded",
                        messages=context_mgr.messages(), trace_path=trace_path, context=run_ctx,
                    )
                    if self.output_sinks is not None:
                        result.deliveries = self.output_sinks.deliver(result)
                    yield self._emit(sink, run_id, "run_end", 0, {"run_id": run_id, "steps": 0, "stopped_reason": "quota_exceeded", "final_output": quota_reason}, run_id=run_id, stopped_reason="quota_exceeded", total_tokens=0, cost_usd=0.0, result=result)
                    return

            if pending_resume is not None:
                pending, approved, note = pending_resume
                if session is None:
                    raise RuntimeError("Cannot resume without a session.")
                yield self._emit_resume_start(sink, run_id, session, run_ctx, pending, approved, note)
                start_step = pending.step + 1
            else:
                yield self._emit(
                    sink, run_id, "run_start", 0,
                    {"run_id": run_id, "branch": self.branch_name, "provider": self.provider.name, "tenant_id": run_ctx.tenant_id, "user_id": run_ctx.user_id, "trace_id": run_ctx.trace_id, "user_prompt": user_prompt or "", "tools": self.tools.names()},
                    run_id=run_id, branch=self.branch_name, provider=self.provider.name, tenant_id=run_ctx.tenant_id, trace_id=run_ctx.trace_id,
                )
                start_step = 1

            yield from self._execute_loop(
                run_id=run_id, context=context_mgr, run_ctx=run_ctx, session=session, cancel_token=cancel_token,
                active_schema=active_schema, sink=sink, trace_path=trace_path,
                dry_run=self.dry_run if dry_run is None else dry_run,
                stream_tokens=self.stream_tokens if stream_tokens is None else stream_tokens,
                start_step=start_step, pending_resume=pending_resume,
            )
        finally:
            reset_current_context(ctx_token)

    def _emit_resume_start(
        self, sink: TraceSink | None, run_id: str, session: Session, run_ctx: RunContext, pending: PendingApproval, approved: bool, note: str
    ) -> Event:
        if sink is not None:
            sink.emit(
                run_id,
                "run_resume",
                self._sanitize_trace(
                    {"run_id": run_id, "session_id": session.session_id, "approved": approved, "note": note, "tenant_id": run_ctx.tenant_id, "trace_id": run_ctx.trace_id}
                ),
            )
        return Event(type="run_start", step=pending.step, data={"run_id": run_id, "resumed": True, "approved": approved, "session_id": session.session_id})

    def run_stream(self, user_prompt: str, **kwargs: Any) -> Iterator[Event]:
        yield from self._start_stream(user_prompt=user_prompt, **kwargs)

    def resume_stream(self, session: Session, *, approved: bool, approver_note: str = "", **kwargs: Any) -> Iterator[Event]:
        if session.pending_approval is None:
            raise ValueError("Session has no pending approval to resume.")
        pending = session.pending_approval
        session.pending_approval = None
        yield from self._start_stream(session=session, pending_resume=(pending, approved, approver_note), **kwargs)

    @staticmethod
    def _consume(events: Iterator[Event], on_event: Callable[[Event], None] | None) -> RunResult:
        final_result: RunResult | None = None
        for ev in events:
            if on_event is not None:
                on_event(ev)
            if ev.type == "run_end" and "result" in ev.data:
                final_result = ev.data["result"]
        if final_result is None:
            raise RuntimeError("Run stream terminated without a run_end result.")
        return final_result

    def run(self, user_prompt: str, *, on_event: Callable[[Event], None] | None = None, **kwargs: Any) -> RunResult:
        return self._consume(self.run_stream(user_prompt, **kwargs), on_event)

    def resume(self, session: Session, *, approved: bool, approver_note: str = "", on_event: Callable[[Event], None] | None = None, **kwargs: Any) -> RunResult:
        return self._consume(self.resume_stream(session, approved=approved, approver_note=approver_note, **kwargs), on_event)

    async def arun(self, user_prompt: str, **kwargs: Any) -> RunResult:
        return await asyncio.to_thread(self.run, user_prompt, **kwargs)

    async def aresume(self, session: Session, *, approved: bool, approver_note: str = "", **kwargs: Any) -> RunResult:
        return await asyncio.to_thread(self.resume, session, approved=approved, approver_note=approver_note, **kwargs)

    async def arun_stream(self, user_prompt: str, **kwargs: Any) -> AsyncIterator[Event]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[Event | BaseException | None] = asyncio.Queue()

        def _produce() -> None:
            try:
                for ev in self.run_stream(user_prompt, **kwargs):
                    loop.call_soon_threadsafe(q.put_nowait, ev)
            except BaseException as exc:  # noqa: BLE001
                loop.call_soon_threadsafe(q.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(q.put_nowait, None)

        threading.Thread(target=contextvars.copy_context().run, args=(_produce,), daemon=True).start()
        while True:
            item = await q.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            yield item
