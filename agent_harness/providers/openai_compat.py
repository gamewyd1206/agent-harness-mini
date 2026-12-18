"""OpenAI-compatible provider (OpenAI, DeepSeek, Qwen, vLLM, Ollama, OpenRouter)."""

from __future__ import annotations

import json
import os
from typing import Any, Callable

from ..core.tools import ToolSpec
from ..core.types import Message, ModelResponse, ToolCall, Usage
from .base import BaseProvider, post_json


class OpenAICompatProvider(BaseProvider):
    """Works with any OpenAI /v1/chat/completions compatible endpoint."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.2,
        timeout_s: float = 60.0,
        http_post: Callable[..., dict[str, Any]] = post_json,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.http_post = http_post
        self.name = f"openai_compat:{model}"

    def build_payload(self, messages: list[Message], tools: list[ToolSpec]) -> dict[str, Any]:
        serialized: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "assistant" and msg.tool_calls:
                serialized.append(
                    {
                        "role": "assistant",
                        "content": msg.content or None,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                                },
                            }
                            for tc in msg.tool_calls
                        ],
                    }
                )
            elif msg.role == "tool":
                serialized.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id or "",
                        "content": msg.content,
                    }
                )
            else:
                serialized.append({"role": msg.role, "content": msg.content})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": serialized,
            "temperature": self.temperature,
        }
        if tools:
            payload["tools"] = [t.to_openai_schema() for t in tools]
            payload["tool_choice"] = "auto"
        return payload

    def parse_response(self, data: dict[str, Any]) -> ModelResponse:
        choice = data["choices"][0]
        msg = choice["message"]
        tool_calls: list[ToolCall] = []

        for tc in msg.get("tool_calls") or []:
            raw_args = tc.get("function", {}).get("arguments", "{}")
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                parsed_args = {"raw": raw_args}
            tool_calls.append(
                ToolCall(
                    id=tc.get("id", f"call_{len(tool_calls) + 1}"),
                    name=tc["function"]["name"],
                    arguments=parsed_args,
                )
            )

        usage_raw = data.get("usage") or {}
        usage = Usage(
            prompt_tokens=int(usage_raw.get("prompt_tokens", 0)),
            completion_tokens=int(usage_raw.get("completion_tokens", 0)),
            total_tokens=int(usage_raw.get("total_tokens", 0)),
        )
        return ModelResponse(
            content=msg.get("content") or "",
            tool_calls=tool_calls,
            usage=usage,
            finish_reason=choice.get("finish_reason") or "stop",
            raw=data,
        )

    def generate(self, messages: list[Message], tools: list[ToolSpec]) -> ModelResponse:
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = self.build_payload(messages, tools)
        data = self.http_post(url, payload, headers, self.timeout_s)
        return self.parse_response(data)
