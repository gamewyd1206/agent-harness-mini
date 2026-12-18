"""Base provider interface and zero-dependency HTTP JSON helper."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
from typing import Any, Iterator
from urllib import error, request

from ..core.tools import ToolSpec
from ..core.types import Message, ModelResponse


class ProviderHTTPError(RuntimeError):
    """HTTP error raised by provider endpoints with retryability metadata."""

    RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504, 529})

    def __init__(
        self,
        status_code: int,
        url: str,
        body: str,
        retry_after: float | None = None,
    ) -> None:
        self.status_code = status_code
        self.url = url
        self.body = body
        self.retry_after = retry_after
        super().__init__(f"HTTP {status_code} from {url}: {body}")

    @property
    def retryable(self) -> bool:
        return self.status_code in self.RETRYABLE_STATUS_CODES


def _parse_retry_after(headers: Any) -> float | None:
    if headers is None:
        return None
    raw = headers.get("Retry-After")
    if not raw:
        return None
    text = str(raw).strip()
    try:
        val = float(text)
        return val if val >= 0 else None
    except ValueError:
        try:
            dt = parsedate_to_datetime(text)
        except (TypeError, ValueError):
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())


def post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float = 60.0,
    *,
    raw_body: bytes | None = None,
    allow_non_json: bool = False,
) -> dict[str, Any]:
    """Minimal stdlib HTTP POST returning decoded JSON."""
    body = raw_body if raw_body is not None else json.dumps(payload).encode("utf-8")
    req = request.Request(url, data=body, headers=headers, method="POST")
    try:
        with request.urlopen(req, timeout=timeout_s) as resp:
            raw_text = resp.read().decode("utf-8", errors="replace")
            if not allow_non_json:
                return json.loads(raw_text)
            if not raw_text.strip():
                return {}
            try:
                parsed = json.loads(raw_text)
            except json.JSONDecodeError:
                return {"raw": raw_text}
            return parsed if isinstance(parsed, dict) else {"data": parsed}
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        retry_after = _parse_retry_after(exc.headers)
        raise ProviderHTTPError(exc.code, url, detail, retry_after=retry_after) from exc


def post_sse(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float = 60.0,
) -> Iterator[tuple[str | None, str]]:
    """Minimal stdlib HTTP POST returning parsed Server-Sent Events (event_name, data)."""
    body = json.dumps(payload).encode("utf-8")
    merged_headers = {"Accept": "text/event-stream", **headers}
    req = request.Request(url, data=body, headers=merged_headers, method="POST")
    try:
        with request.urlopen(req, timeout=timeout_s) as resp:
            event_name: str | None = None
            data_lines: list[str] = []
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if line == "":
                    if data_lines:
                        yield event_name, "\n".join(data_lines)
                        event_name = None
                        data_lines = []
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    event_name = line[6:].strip()
                elif line.startswith("data:"):
                    val = line[5:]
                    data_lines.append(val[1:] if val.startswith(" ") else val)
            if data_lines:
                yield event_name, "\n".join(data_lines)
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        retry_after = _parse_retry_after(exc.headers)
        raise ProviderHTTPError(exc.code, url, detail, retry_after=retry_after) from exc


class BaseProvider(ABC):
    name: str = "base"

    @abstractmethod
    def generate(self, messages: list[Message], tools: list[ToolSpec]) -> ModelResponse:
        """Send messages and tool definitions to the model and return a normalized ModelResponse."""

    def generate_stream(self, messages: list[Message], tools: list[ToolSpec]) -> Iterator[str | ModelResponse]:
        """Yield text deltas (str) followed by the final normalized ModelResponse."""
        yield self.generate(messages, tools)
