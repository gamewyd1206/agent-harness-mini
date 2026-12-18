"""Deterministic result delivery primitives: OutputSink, File/Webhook/IM sinks, and DeliveryPipeline."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import io
import json
from pathlib import Path
import time
from typing import Any, Callable, Protocol, runtime_checkable
from urllib import error as urllib_error

from ..providers.base import ProviderHTTPError, post_json
from .types import RunResult


@dataclass
class DeliveryReceipt:
    """Audit record returned by each OutputSink delivery attempt."""

    sink_name: str
    ok: bool
    target: str = ""
    detail: str = ""
    attempts: int = 1
    skipped: bool = False


@runtime_checkable
class OutputSink(Protocol):
    """Protocol for deterministic post-run result archiving or notification."""

    name: str

    def deliver(self, result: RunResult) -> DeliveryReceipt: ...


def _result_record(result: RunResult) -> dict[str, Any]:
    return {
        "run_id": result.run_id,
        "branch": result.branch,
        "provider": result.provider,
        "tenant_id": result.context.tenant_id if result.context else "default",
        "user_id": result.context.user_id if result.context else "anonymous",
        "trace_id": result.context.trace_id if result.context else "",
        "stopped_reason": result.stopped_reason,
        "steps": result.steps,
        "total_tokens": result.usage.total_tokens,
        "cost_usd": result.cost_usd,
        "final_output": result.final_output,
        "parsed_output": result.parsed_output,
    }


def format_result(result: RunResult, fmt: str = "markdown") -> str:
    """Render a RunResult into markdown, json, jsonl, or plain text."""
    kind = fmt.lower()
    if kind == "text":
        return result.final_output
    if kind == "json":
        return json.dumps(_result_record(result), ensure_ascii=False, indent=2)
    if kind == "jsonl":
        return json.dumps(_result_record(result), ensure_ascii=False)
    if kind == "markdown":
        tenant = result.context.tenant_id if result.context else "default"
        lines = [
            f"# Run `{result.run_id}` ({result.branch})",
            "",
            f"- **Status**: `{result.stopped_reason}` | **Tenant**: `{tenant}` | **Provider**: `{result.provider}`",
            f"- **Steps**: `{result.steps}` | **Tokens**: `{result.usage.total_tokens}` | **Cost**: `${result.cost_usd:.6f}`",
            "",
            "## Output",
            "",
            result.final_output or "_(empty)_",
        ]
        if result.parsed_output is not None:
            lines.extend(["", "## Structured Output", "", "```json", json.dumps(result.parsed_output, ensure_ascii=False, indent=2), "```"])
        return "\n".join(lines) + "\n"
    raise ValueError(f"Unsupported output format: {fmt!r}")


def _safe_placeholder(value: str) -> str:
    return value.replace("/", "_").replace("\\", "_").replace("..", "_").replace(":", "_")


class FileOutputSink:
    """Archives RunResult to local files using sanitized path templates and formats."""

    def __init__(
        self,
        path_template: str | Path,
        *,
        fmt: str = "markdown",
        append: bool = False,
        formatter: Callable[[RunResult], str] | None = None,
        name: str = "file",
    ) -> None:
        self.path_template = str(path_template)
        self.fmt = fmt.lower()
        self.append = append
        self.formatter = formatter
        self.name = name

    def _resolve_path(self, result: RunResult) -> Path:
        ctx = result.context
        mapping = {
            "tenant_id": _safe_placeholder(ctx.tenant_id if ctx else "default"),
            "user_id": _safe_placeholder(ctx.user_id if ctx else "anonymous"),
            "branch": _safe_placeholder(result.branch),
            "run_id": _safe_placeholder(result.run_id),
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "stopped_reason": _safe_placeholder(result.stopped_reason),
        }
        return Path(self.path_template.format(**mapping))

    def deliver(self, result: RunResult) -> DeliveryReceipt:
        target = self._resolve_path(result)
        target.parent.mkdir(parents=True, exist_ok=True)

        if self.formatter is not None:
            content = self.formatter(result)
            mode = "a" if self.append else "w"
            with target.open(mode, encoding="utf-8") as fh:
                fh.write(content)
            return DeliveryReceipt(sink_name=self.name, ok=True, target=str(target), detail=f"wrote {len(content)} chars")

        if self.fmt == "csv":
            write_header = not target.exists() or target.stat().st_size == 0
            rec = _result_record(result)
            buf = io.StringIO()
            writer = csv.writer(buf)
            if write_header:
                writer.writerow(["run_id", "branch", "tenant_id", "user_id", "stopped_reason", "steps", "total_tokens", "cost_usd", "final_output"])
            writer.writerow([
                rec["run_id"],
                rec["branch"],
                rec["tenant_id"],
                rec["user_id"],
                rec["stopped_reason"],
                rec["steps"],
                rec["total_tokens"],
                f"{rec['cost_usd']:.6f}",
                rec["final_output"],
            ])
            with target.open("a", encoding="utf-8", newline="") as fh:
                fh.write(buf.getvalue())
            return DeliveryReceipt(sink_name=self.name, ok=True, target=str(target), detail="appended csv row")

        content = format_result(result, self.fmt)
        if self.fmt == "jsonl":
            with target.open("a", encoding="utf-8") as fh:
                fh.write(content + "\n")
        else:
            mode = "a" if self.append else "w"
            with target.open(mode, encoding="utf-8") as fh:
                fh.write(content)
        return DeliveryReceipt(sink_name=self.name, ok=True, target=str(target), detail=f"wrote {self.fmt}")


class WebhookOutputSink:
    """Delivers RunResult to HTTP webhooks with idempotency header, optional HMAC-SHA256, and retries."""

    def __init__(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        secret: str | None = None,
        payload_builder: Callable[[RunResult], dict[str, Any]] | None = None,
        timeout_s: float = 15.0,
        max_retries: int = 2,
        http_post: Callable[..., dict[str, Any]] = post_json,
        name: str = "webhook",
    ) -> None:
        self.url = url
        self.headers = dict(headers or {})
        self.secret = secret
        self.payload_builder = payload_builder
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.http_post = http_post
        self.name = name

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        if isinstance(exc, ProviderHTTPError):
            return exc.retryable
        return isinstance(exc, (urllib_error.URLError, TimeoutError, ConnectionError))

    def build_headers(self, result: RunResult, payload: dict[str, Any]) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "X-Idempotency-Key": result.run_id,
            **self.headers,
        }
        if self.secret:
            canonical = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
            sig = hmac.new(self.secret.encode("utf-8"), canonical, hashlib.sha256).hexdigest()
            headers["X-Signature-256"] = f"sha256={sig}"
        return headers

    def deliver(self, result: RunResult) -> DeliveryReceipt:
        payload = self.payload_builder(result) if self.payload_builder else _result_record(result)
        headers = self.build_headers(result, payload)

        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 2):
            try:
                self.http_post(self.url, payload, headers, self.timeout_s)
                return DeliveryReceipt(sink_name=self.name, ok=True, target=self.url, detail="delivered", attempts=attempt)
            except Exception as exc:
                last_err = exc
                if attempt > self.max_retries or not self._is_retryable(exc):
                    return DeliveryReceipt(
                        sink_name=self.name,
                        ok=False,
                        target=self.url,
                        detail=f"{type(exc).__name__}: {exc}",
                        attempts=attempt,
                    )
                time.sleep(0.1 * (2 ** (attempt - 1)))
        return DeliveryReceipt(sink_name=self.name, ok=False, target=self.url, detail=str(last_err))


def feishu_webhook_sink(
    url: str,
    *,
    title: str = "Agent Harness Report",
    secret: str | None = None,
    http_post: Callable[..., dict[str, Any]] = post_json,
    name: str = "feishu",
) -> WebhookOutputSink:
    """Create a Feishu custom-bot interactive card sink."""

    def _build(res: RunResult) -> dict[str, Any]:
        body = (
            f"**Branch:** {res.branch} | **Status:** {res.stopped_reason}\n"
            f"**Tokens:** {res.usage.total_tokens} | **Cost:** ${res.cost_usd:.6f}\n\n"
            f"{res.final_output[:3000]}"
        )
        return {
            "msg_type": "interactive",
            "card": {
                "header": {"title": {"tag": "plain_text", "content": f"{title} ({res.run_id})"}},
                "elements": [{"tag": "markdown", "content": body}],
            },
        }

    return WebhookOutputSink(url, secret=secret, payload_builder=_build, http_post=http_post, name=name)


def wecom_webhook_sink(
    url: str,
    *,
    title: str = "Agent Harness Report",
    http_post: Callable[..., dict[str, Any]] = post_json,
    name: str = "wecom",
) -> WebhookOutputSink:
    """Create a WeCom (Enterprise WeChat) group-bot markdown sink."""

    def _build(res: RunResult) -> dict[str, Any]:
        content = (
            f"### {title} (`{res.run_id}`)\n"
            f"> Branch: `{res.branch}` | Status: `{res.stopped_reason}` | Tokens: `{res.usage.total_tokens}`\n\n"
            f"{res.final_output[:3000]}"
        )
        return {"msg_type": "markdown", "markdown": {"content": content}}

    return WebhookOutputSink(url, payload_builder=_build, http_post=http_post, name=name)


def dingtalk_webhook_sink(
    url: str,
    *,
    title: str = "Agent Harness Report",
    http_post: Callable[..., dict[str, Any]] = post_json,
    name: str = "dingtalk",
) -> WebhookOutputSink:
    """Create a DingTalk group-bot markdown sink."""

    def _build(res: RunResult) -> dict[str, Any]:
        text = (
            f"### {title} ({res.run_id})\n"
            f"- Branch: {res.branch} | Status: {res.stopped_reason}\n\n"
            f"{res.final_output[:3000]}"
        )
        return {"msgtype": "markdown", "markdown": {"title": title, "text": text}}

    return WebhookOutputSink(url, payload_builder=_build, http_post=http_post, name=name)


class CallbackOutputSink:
    """Adapts an arbitrary Python callback into an OutputSink."""

    def __init__(self, fn: Callable[[RunResult], Any], *, name: str = "callback") -> None:
        self.fn = fn
        self.name = name

    def deliver(self, result: RunResult) -> DeliveryReceipt:
        out = self.fn(result)
        detail = str(out) if out is not None else "ok"
        return DeliveryReceipt(sink_name=self.name, ok=True, target=self.name, detail=detail)


@dataclass
class DeliveryRoute:
    """Conditional route filtering by stopped_reason and/or custom predicate."""

    sink: OutputSink
    on_reasons: tuple[str, ...] = ()
    predicate: Callable[[RunResult], bool] | None = None

    def __post_init__(self) -> None:
        self.on_reasons = tuple(self.on_reasons)

    def matches(self, result: RunResult) -> bool:
        if self.on_reasons and result.stopped_reason not in self.on_reasons:
            return False
        if self.predicate is not None and not self.predicate(result):
            return False
        return True


class DeliveryPipeline:
    """Routes a finished RunResult across multiple OutputSinks with failure isolation."""

    def __init__(self, routes: list[DeliveryRoute | OutputSink] | None = None) -> None:
        self.routes: list[DeliveryRoute] = [
            item if isinstance(item, DeliveryRoute) else DeliveryRoute(sink=item)
            for item in (routes or [])
        ]

    def deliver(self, result: RunResult) -> list[DeliveryReceipt]:
        receipts: list[DeliveryReceipt] = []
        for route in self.routes:
            if not route.matches(result):
                receipts.append(DeliveryReceipt(sink_name=route.sink.name, ok=True, skipped=True, detail="route skipped"))
                continue
            try:
                receipts.append(route.sink.deliver(result))
            except Exception as exc:
                receipts.append(
                    DeliveryReceipt(
                        sink_name=route.sink.name,
                        ok=False,
                        detail=f"{type(exc).__name__}: {exc}",
                    )
                )
        return receipts
