"""Base provider interface and zero-dependency HTTP JSON helper."""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
from typing import Any
from urllib import error, request

from ..core.tools import ToolSpec
from ..core.types import Message, ModelResponse


def post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Minimal stdlib HTTP POST returning decoded JSON."""
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(url, data=body, headers=headers, method="POST")
    try:
        with request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc


class BaseProvider(ABC):
    name: str = "base"

    @abstractmethod
    def generate(self, messages: list[Message], tools: list[ToolSpec]) -> ModelResponse:
        """Send messages and tool definitions to the model and return a normalized ModelResponse."""
