"""Deterministic result delivery primitives: OutputSink, File/Webhook/IM sinks, and DeliveryPipeline."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import io
import ipaddress
import json
from pathlib import Path
import socket
import threading
import time
from typing import Any, Callable, Protocol, runtime_checkable
from urllib import error as urllib_error, parse as urllib_parse
import uuid

from ..providers.base import ProviderHTTPError, post_json
from .session import atomic_write_text
from .types import RunContext, RunResult, Usage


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
        self._lock = threading.Lock()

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
            if self.append:
                with self._lock, target.open("a", encoding="utf-8") as fh:
                    fh.write(content)
            else:
                atomic_write_text(target, content)
            return DeliveryReceipt(sink_name=self.name, ok=True, target=str(target), detail=f"wrote {len(content)} chars")

        if self.fmt == "csv":
            rec = _result_record(result)
            with self._lock:
                write_header = not target.exists() or target.stat().st_size == 0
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
            with self._lock, target.open("a", encoding="utf-8") as fh:
                fh.write(content + "\n")
        elif self.append:
            with self._lock, target.open("a", encoding="utf-8") as fh:
                fh.write(content)
        else:
            atomic_write_text(target, content)
        return DeliveryReceipt(sink_name=self.name, ok=True, target=str(target), detail=f"wrote {self.fmt}")


def _is_blocked_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_webhook_url(url: str, *, allow_private_hosts: bool = True) -> None:
    """Validate webhook URL scheme and optionally block localhost/private/metadata SSRF targets."""
    parsed = urllib_parse.urlparse(url)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"Invalid webhook URL (must be http/https with hostname): {url!r}")
    if allow_private_hosts:
        return

    host = parsed.hostname.lower().rstrip(".")
    if host in {"localhost", "metadata.google.internal"} or host.endswith((".localhost", ".local", ".internal")):
        raise ValueError(f"Blocked private/local webhook host: {host!r}")
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, None)
        except OSError:
            return
        for info in infos:
            addr_raw = info[4][0].split("%", 1)[0]
            try:
                resolved = ipaddress.ip_address(addr_raw)
            except ValueError:
                continue
            if _is_blocked_ip(resolved):
                raise ValueError(f"Blocked webhook host '{host}' resolving to private IP {resolved}.")
    else:
        if _is_blocked_ip(ip_obj):
            raise ValueError(f"Blocked private/loopback webhook IP: {host!r}")


def verify_webhook_signature(raw_body: bytes, signature_header: str, secret: str) -> bool:
    """Verify X-Signature-256 ('sha256=<hex>') against raw HTTP body bytes."""
    if not signature_header or not secret:
        return False
    expected = "sha256=" + hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature_header.strip())


class WebhookOutputSink:
    """Delivers RunResult to HTTP webhooks with SSRF guard, idempotency header, HMAC-SHA256, and retries."""

    def __init__(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        secret: str | None = None,
        payload_builder: Callable[[RunResult], dict[str, Any]] | None = None,
        timeout_s: float = 15.0,
        max_retries: int = 2,
        allow_private_hosts: bool = True,
        http_post: Callable[..., dict[str, Any]] = post_json,
        name: str = "webhook",
    ) -> None:
        validate_webhook_url(url, allow_private_hosts=allow_private_hosts)
        self.url = url
        self.headers = dict(headers or {})
        self.secret = secret
        self.payload_builder = payload_builder
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.allow_private_hosts = allow_private_hosts
        self.http_post = http_post
        self.name = name

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        if isinstance(exc, ProviderHTTPError):
            return exc.retryable
        return isinstance(exc, (urllib_error.URLError, TimeoutError, ConnectionError))

    @staticmethod
    def serialize_canonical(payload: dict[str, Any]) -> bytes:
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")

    def build_headers(self, result: RunResult, payload: dict[str, Any], *, raw_body: bytes | None = None) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "X-Idempotency-Key": result.run_id,
            **self.headers,
        }
        if self.secret:
            body_bytes = raw_body if raw_body is not None else self.serialize_canonical(payload)
            sig = hmac.new(self.secret.encode("utf-8"), body_bytes, hashlib.sha256).hexdigest()
            headers["X-Signature-256"] = f"sha256={sig}"
        return headers

    def deliver(self, result: RunResult) -> DeliveryReceipt:
        payload = self.payload_builder(result) if self.payload_builder else _result_record(result)
        canonical = self.serialize_canonical(payload)
        headers = self.build_headers(result, payload, raw_body=canonical)

        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 2):
            try:
                if self.http_post is post_json:
                    self.http_post(self.url, payload, headers, self.timeout_s, raw_body=canonical, allow_non_json=True)
                else:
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
    allow_private_hosts: bool = True,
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

    return WebhookOutputSink(
        url, secret=secret, payload_builder=_build, allow_private_hosts=allow_private_hosts, http_post=http_post, name=name
    )


def wecom_webhook_sink(
    url: str,
    *,
    title: str = "Agent Harness Report",
    allow_private_hosts: bool = True,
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

    return WebhookOutputSink(
        url, payload_builder=_build, allow_private_hosts=allow_private_hosts, http_post=http_post, name=name
    )


def dingtalk_webhook_sink(
    url: str,
    *,
    title: str = "Agent Harness Report",
    allow_private_hosts: bool = True,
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

    return WebhookOutputSink(
        url, payload_builder=_build, allow_private_hosts=allow_private_hosts, http_post=http_post, name=name
    )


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


@dataclass
class DeadLetterEntry:
    """Persisted record of a failed OutputSink delivery for later replay."""

    entry_id: str
    run_id: str
    sink_name: str
    error: str
    created_at: str
    result_snapshot: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "run_id": self.run_id,
            "sink_name": self.sink_name,
            "error": self.error,
            "created_at": self.created_at,
            "result_snapshot": self.result_snapshot,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DeadLetterEntry":
        return cls(
            entry_id=data["entry_id"],
            run_id=data["run_id"],
            sink_name=data["sink_name"],
            error=data.get("error", ""),
            created_at=data.get("created_at", ""),
            result_snapshot=dict(data.get("result_snapshot") or {}),
        )

    def to_run_result(self) -> RunResult:
        snap = self.result_snapshot
        return RunResult(
            run_id=snap["run_id"],
            branch=snap.get("branch", "general"),
            provider=snap.get("provider", "unknown"),
            final_output=snap.get("final_output", ""),
            steps=int(snap.get("steps", 0)),
            stopped_reason=snap.get("stopped_reason", "completed"),
            usage=Usage(total_tokens=int(snap.get("total_tokens", 0))),
            cost_usd=float(snap.get("cost_usd", 0.0)),
            parsed_output=snap.get("parsed_output"),
            context=RunContext(
                tenant_id=snap.get("tenant_id", "default"),
                user_id=snap.get("user_id", "anonymous"),
                trace_id=snap.get("trace_id", ""),
            ),
        )


@runtime_checkable
class DeadLetterStore(Protocol):
    """Persistence protocol for failed delivery replay (DLQ)."""

    def add(self, entry: DeadLetterEntry) -> None: ...

    def list_entries(self) -> list[DeadLetterEntry]: ...

    def remove(self, entry_id: str) -> None: ...


class MemoryDeadLetterStore:
    """Thread-safe in-memory DeadLetterStore."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: dict[str, DeadLetterEntry] = {}

    def add(self, entry: DeadLetterEntry) -> None:
        with self._lock:
            self._items[entry.entry_id] = entry

    def list_entries(self) -> list[DeadLetterEntry]:
        with self._lock:
            return list(self._items.values())

    def remove(self, entry_id: str) -> None:
        with self._lock:
            self._items.pop(entry_id, None)


class FileDeadLetterStore:
    """Persists failed deliveries as <entry_id>.dlq.json files."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path_for(self, entry_id: str) -> Path:
        safe = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in entry_id)
        return self.directory / f"{safe}.dlq.json"

    def add(self, entry: DeadLetterEntry) -> None:
        atomic_write_text(
            self._path_for(entry.entry_id),
            json.dumps(entry.to_dict(), ensure_ascii=False, indent=2),
        )

    def list_entries(self) -> list[DeadLetterEntry]:
        entries: list[DeadLetterEntry] = []
        for p in sorted(self.directory.glob("*.dlq.json")):
            entries.append(DeadLetterEntry.from_dict(json.loads(p.read_text(encoding="utf-8"))))
        return entries

    def remove(self, entry_id: str) -> None:
        target = self._path_for(entry_id)
        if target.is_file():
            target.unlink()


class DeliveryPipeline:
    """Routes a finished RunResult across multiple OutputSinks with failure isolation and optional DLQ."""

    def __init__(
        self,
        routes: list[DeliveryRoute | OutputSink] | None = None,
        *,
        dead_letter_store: DeadLetterStore | None = None,
    ) -> None:
        self.routes: list[DeliveryRoute] = [
            item if isinstance(item, DeliveryRoute) else DeliveryRoute(sink=item)
            for item in (routes or [])
        ]
        self.dead_letter_store = dead_letter_store

    def _record_dlq(self, result: RunResult, receipt: DeliveryReceipt) -> None:
        if self.dead_letter_store is None:
            return
        entry = DeadLetterEntry(
            entry_id=f"dlq_{uuid.uuid4().hex[:10]}",
            run_id=result.run_id,
            sink_name=receipt.sink_name,
            error=receipt.detail,
            created_at=datetime.now(timezone.utc).isoformat(),
            result_snapshot=_result_record(result),
        )
        self.dead_letter_store.add(entry)

    def deliver(self, result: RunResult) -> list[DeliveryReceipt]:
        receipts: list[DeliveryReceipt] = []
        for route in self.routes:
            if not route.matches(result):
                receipts.append(DeliveryReceipt(sink_name=route.sink.name, ok=True, skipped=True, detail="route skipped"))
                continue
            try:
                receipt = route.sink.deliver(result)
            except Exception as exc:
                receipt = DeliveryReceipt(
                    sink_name=route.sink.name,
                    ok=False,
                    detail=f"{type(exc).__name__}: {exc}",
                )
            if not receipt.ok and not receipt.skipped:
                self._record_dlq(result, receipt)
            receipts.append(receipt)
        return receipts

    def retry_dead_letters(self) -> list[DeliveryReceipt]:
        """Replay stored dead letters against matching sinks; remove entries that succeed."""
        if self.dead_letter_store is None:
            return []
        receipts: list[DeliveryReceipt] = []
        sink_map = {route.sink.name: route.sink for route in self.routes}
        for entry in self.dead_letter_store.list_entries():
            sink = sink_map.get(entry.sink_name)
            if sink is None:
                receipts.append(DeliveryReceipt(sink_name=entry.sink_name, ok=False, detail="sink not found for DLQ replay"))
                continue
            res = entry.to_run_result()
            try:
                receipt = sink.deliver(res)
            except Exception as exc:
                receipt = DeliveryReceipt(sink_name=entry.sink_name, ok=False, detail=f"{type(exc).__name__}: {exc}")
            if receipt.ok:
                self.dead_letter_store.remove(entry.entry_id)
            receipts.append(receipt)
        return receipts
