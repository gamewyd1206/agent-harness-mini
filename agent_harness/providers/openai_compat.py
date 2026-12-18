"""OpenAI-compatible provider (OpenAI, DeepSeek, Qwen, vLLM, Ollama, OpenRouter)."""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Iterator

from ..core.tools import ToolSpec
from ..core.types import Message, ModelResponse, ToolCall, Usage
from .base import BaseProvider, ProviderHTTPError, post_json, post_sse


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
        include_stream_usage: bool = True,
        http_post: Callable[..., dict[str, Any]] = post_json,
        http_stream: Callable[..., Iterator[tuple[str | None, str]]] = post_sse,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.include_stream_usage = include_stream_usage
        self.http_post = http_post
        self.http_stream = http_stream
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
            elif msg.role == "user" and msg.attachments:
                parts: list[dict[str, Any]] = []
                if msg.content:
                    parts.append({"type": "text", "text": msg.content})
                for att in msg.attachments:
                    url = att.url or f"data:{att.media_type};base64,{att.data_base64 or ''}"
                    parts.append({"type": "image_url", "image_url": {"url": url}})
                serialized.append({"role": "user", "content": parts})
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
        if data.get("error"):
            raise ProviderHTTPError(500, f"{self.base_url}/chat/completions", str(data["error"]))
        choices = data.get("choices") or []
        if not choices:
            raise ProviderHTTPError(500, f"{self.base_url}/chat/completions", "Response missing choices")
        choice = choices[0]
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

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def generate(self, messages: list[Message], tools: list[ToolSpec]) -> ModelResponse:
        url = f"{self.base_url}/chat/completions"
        payload = self.build_payload(messages, tools)
        data = self.http_post(url, payload, self._headers(), self.timeout_s)
        return self.parse_response(data)

    def generate_stream(self, messages: list[Message], tools: list[ToolSpec]) -> Iterator[str | ModelResponse]:
        url = f"{self.base_url}/chat/completions"
        payload = self.build_payload(messages, tools)
        payload["stream"] = True
        if self.include_stream_usage:
            payload["stream_options"] = {"include_usage": True}

        text_parts: list[str] = []
        tool_buffers: dict[int, dict[str, Any]] = {}
        finish_reason = "stop"
        usage = Usage()

        for _event_name, raw_data in self.http_stream(url, payload, self._headers(), self.timeout_s):
            stripped = raw_data.strip()
            if not stripped:
                continue
            if stripped == "[DONE]":
                break
            chunk = json.loads(stripped)
            if chunk.get("error"):
                raise ProviderHTTPError(500, url, str(chunk["error"]))
            if chunk.get("usage"):
                u = chunk["usage"]
                usage = Usage(
                    prompt_tokens=int(u.get("prompt_tokens", 0)),
                    completion_tokens=int(u.get("completion_tokens", 0)),
                    total_tokens=int(u.get("total_tokens", 0)),
                )
            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            if choice.get("finish_reason"):
                finish_reason = str(choice["finish_reason"])
            delta = choice.get("delta") or {}
            if delta.get("content"):
                piece = str(delta["content"])
                text_parts.append(piece)
                yield piece
            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index", 0))
                buf = tool_buffers.setdefault(idx, {"id": "", "name": "", "args": []})
                if tc.get("id"):
                    buf["id"] = str(tc["id"])
                fn = tc.get("function") or {}
                if fn.get("name"):
                    buf["name"] += str(fn["name"])
                if fn.get("arguments") is not None:
                    buf["args"].append(str(fn["arguments"]))

        tool_calls: list[ToolCall] = []
        for idx, buf in sorted(tool_buffers.items()):
            raw_args = "".join(buf["args"]) or "{}"
            try:
                parsed_args = json.loads(raw_args)
            except json.JSONDecodeError:
                parsed_args = {"raw": raw_args}
            tool_calls.append(
                ToolCall(
                    id=buf["id"] or f"call_{idx + 1}",
                    name=buf["name"],
                    arguments=parsed_args if isinstance(parsed_args, dict) else {"value": parsed_args},
                )
            )

        yield ModelResponse(
            content="".join(text_parts),
            tool_calls=tool_calls,
            usage=usage,
            finish_reason=finish_reason,
        )
