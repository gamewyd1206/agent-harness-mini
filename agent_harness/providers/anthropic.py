"""Native Anthropic Messages API adapter."""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Iterator

from ..core.tools import ToolSpec
from ..core.types import Message, ModelResponse, ToolCall, Usage
from .base import BaseProvider, ProviderHTTPError, post_json, post_sse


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
        enable_prompt_caching: bool = False,
        http_post: Callable[..., dict[str, Any]] = post_json,
        http_stream: Callable[..., Iterator[tuple[str | None, str]]] = post_sse,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.enable_prompt_caching = enable_prompt_caching
        self.http_post = http_post
        self.http_stream = http_stream
        self.name = f"anthropic:{model}"

    @staticmethod
    def _append_user_blocks(serialized: list[dict[str, Any]], new_blocks: list[dict[str, Any]]) -> None:
        if serialized and serialized[-1]["role"] == "user":
            prev_content = serialized[-1]["content"]
            if isinstance(prev_content, str):
                prev_blocks: list[dict[str, Any]] = [{"type": "text", "text": prev_content}] if prev_content else []
            else:
                prev_blocks = list(prev_content)
            prev_blocks.extend(new_blocks)
            serialized[-1]["content"] = prev_blocks
        else:
            serialized.append({"role": "user", "content": new_blocks})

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
                self._append_user_blocks(
                    serialized,
                    [
                        {
                            "type": "tool_result",
                            "tool_use_id": msg.tool_call_id or "",
                            "content": msg.content,
                        }
                    ],
                )
            else:
                if msg.attachments:
                    blocks = []
                    if msg.content:
                        blocks.append({"type": "text", "text": msg.content})
                    for att in msg.attachments:
                        blk_type = "document" if att.media_type == "application/pdf" else "image"
                        if att.data_base64 is not None:
                            source: dict[str, Any] = {
                                "type": "base64",
                                "media_type": att.media_type,
                                "data": att.data_base64,
                            }
                        else:
                            source = {"type": "url", "url": att.url or ""}
                        blocks.append({"type": blk_type, "source": source})
                    self._append_user_blocks(serialized, blocks)
                elif serialized and serialized[-1]["role"] == "user":
                    self._append_user_blocks(serialized, [{"type": "text", "text": msg.content}])
                else:
                    serialized.append({"role": "user", "content": msg.content})

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": serialized,
        }
        if system_parts:
            system_text = "\n\n".join(system_parts)
            if self.enable_prompt_caching:
                payload["system"] = [
                    {
                        "type": "text",
                        "text": system_text,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            else:
                payload["system"] = system_text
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

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }

    def generate(self, messages: list[Message], tools: list[ToolSpec]) -> ModelResponse:
        url = f"{self.base_url}/v1/messages"
        payload = self.build_payload(messages, tools)
        data = self.http_post(url, payload, self._headers(), self.timeout_s)
        return self.parse_response(data)

    def generate_stream(self, messages: list[Message], tools: list[ToolSpec]) -> Iterator[str | ModelResponse]:
        url = f"{self.base_url}/v1/messages"
        payload = self.build_payload(messages, tools)
        payload["stream"] = True

        texts: list[str] = []
        blocks_by_idx: dict[int, dict[str, Any]] = {}
        prompt_t = 0
        comp_t = 0
        stop_reason = "stop"

        for event_name, raw_data in self.http_stream(url, payload, self._headers(), self.timeout_s):
            stripped = raw_data.strip()
            if not stripped or stripped == "[DONE]":
                continue
            data = json.loads(stripped)
            ev = event_name or data.get("type")
            if ev == "message_start":
                msg_usage = (data.get("message") or {}).get("usage") or {}
                prompt_t = int(msg_usage.get("input_tokens", 0))
            elif ev == "content_block_start":
                idx = int(data.get("index", 0))
                blk = data.get("content_block") or {}
                if blk.get("type") == "tool_use":
                    blocks_by_idx[idx] = {
                        "id": blk.get("id", f"toolu_{idx + 1}"),
                        "name": blk.get("name", ""),
                        "input_parts": [],
                    }
            elif ev == "content_block_delta":
                idx = int(data.get("index", 0))
                delta = data.get("delta") or {}
                if delta.get("type") == "text_delta" and delta.get("text"):
                    piece = str(delta["text"])
                    texts.append(piece)
                    yield piece
                elif delta.get("type") == "input_json_delta" and delta.get("partial_json") is not None:
                    if idx in blocks_by_idx:
                        blocks_by_idx[idx]["input_parts"].append(str(delta["partial_json"]))
            elif ev == "message_delta":
                delta = data.get("delta") or {}
                if delta.get("stop_reason"):
                    stop_reason = str(delta["stop_reason"])
                u = data.get("usage") or {}
                if "output_tokens" in u:
                    comp_t = int(u.get("output_tokens", 0))
            elif ev == "error":
                err = data.get("error") or {}
                err_type = str(err.get("type") or "")
                status = 529 if err_type == "overloaded_error" else (429 if err_type == "rate_limit_error" else 500)
                raise ProviderHTTPError(status, url, str(err.get("message") or data))

        tool_calls: list[ToolCall] = []
        for _idx, blk in sorted(blocks_by_idx.items()):
            raw_json = "".join(blk["input_parts"]) or "{}"
            try:
                parsed = json.loads(raw_json)
            except json.JSONDecodeError:
                parsed = {"raw": raw_json}
            tool_calls.append(
                ToolCall(
                    id=blk["id"],
                    name=blk["name"],
                    arguments=parsed if isinstance(parsed, dict) else {"value": parsed},
                )
            )

        yield ModelResponse(
            content="".join(texts).strip(),
            tool_calls=tool_calls,
            usage=Usage(prompt_tokens=prompt_t, completion_tokens=comp_t, total_tokens=prompt_t + comp_t),
            finish_reason=stop_reason,
        )
