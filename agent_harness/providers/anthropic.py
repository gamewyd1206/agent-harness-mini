"""Native Anthropic Messages API adapter."""

from __future__ import annotations

import os
from typing import Any, Callable

from ..core.tools import ToolSpec
from ..core.types import Message, ModelResponse, ToolCall, Usage
from .base import BaseProvider, post_json


class AnthropicProvider(BaseProvider):
    """Direct Anthropic /v1/messages adapter with tool_use support."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        *,
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com",
        max_tokens: int = 2048,
        timeout_s: float = 60.0,
        http_post: Callable[..., dict[str, Any]] = post_json,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.http_post = http_post
        self.name = f"anthropic:{model}"

    def build_payload(self, messages: list[Message], tools: list[ToolSpec]) -> dict[str, Any]:
        system_parts: list[str] = []
        serialized: list[dict[str, Any]] = []

        for msg in messages:
            if msg.role == "system":
                system_parts.append(msg.content)
            elif msg.role == "assistant":
                blocks: list[dict[str, Any]] = []
                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    )
                serialized.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
            elif msg.role == "tool":
                serialized.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": msg.tool_call_id or "",
                                "content": msg.content,
                            }
                        ],
                    }
                )
            else:
                serialized.append({"role": "user", "content": msg.content})

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": serialized,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        if tools:
            payload["tools"] = [t.to_anthropic_schema() for t in tools]
        return payload

    def parse_response(self, data: dict[str, Any]) -> ModelResponse:
        texts: list[str] = []
        tool_calls: list[ToolCall] = []

        for block in data.get("content", []):
            if block.get("type") == "text":
                texts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block.get("id", f"toolu_{len(tool_calls) + 1}"),
                        name=block["name"],
                        arguments=block.get("input") or {},
                    )
                )

        usage_raw = data.get("usage") or {}
        prompt_t = int(usage_raw.get("input_tokens", 0))
        comp_t = int(usage_raw.get("output_tokens", 0))
        return ModelResponse(
            content="\n".join(texts).strip(),
            tool_calls=tool_calls,
            usage=Usage(prompt_tokens=prompt_t, completion_tokens=comp_t, total_tokens=prompt_t + comp_t),
            finish_reason=data.get("stop_reason") or "stop",
            raw=data,
        )

    def generate(self, messages: list[Message], tools: list[ToolSpec]) -> ModelResponse:
        url = f"{self.base_url}/v1/messages"
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        payload = self.build_payload(messages, tools)
        data = self.http_post(url, payload, headers, self.timeout_s)
        return self.parse_response(data)
