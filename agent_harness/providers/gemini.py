"""Native Google Gemini generateContent REST adapter."""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Iterator

from ..core.tools import ToolSpec
from ..core.types import Message, ModelResponse, ToolCall, Usage
from .base import BaseProvider, ProviderHTTPError, post_json, post_sse


class GeminiProvider(BaseProvider):
    """Direct Gemini REST API adapter with function calling."""

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        *,
        api_key: str | None = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_s: float = 60.0,
        http_post: Callable[..., dict[str, Any]] = post_json,
        http_stream: Callable[..., Iterator[tuple[str | None, str]]] = post_sse,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.http_post = http_post
        self.http_stream = http_stream
        self.name = f"gemini:{model}"

    @staticmethod
    def _append_user_parts(contents: list[dict[str, Any]], new_parts: list[dict[str, Any]]) -> None:
        if contents and contents[-1]["role"] == "user":
            contents[-1]["parts"].extend(new_parts)
        else:
            contents.append({"role": "user", "parts": new_parts})

    def build_payload(self, messages: list[Message], tools: list[ToolSpec]) -> dict[str, Any]:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []

        for msg in messages:
            if msg.role == "system":
                system_parts.append(msg.content)
            elif msg.role == "assistant":
                parts: list[dict[str, Any]] = []
                if msg.content:
                    parts.append({"text": msg.content})
                for tc in msg.tool_calls:
                    part: dict[str, Any] = {"functionCall": {"name": tc.name, "args": tc.arguments}}
                    if "thought_signature" in tc.metadata:
                        part["thoughtSignature"] = tc.metadata["thought_signature"]
                    parts.append(part)
                contents.append({"role": "model", "parts": parts or [{"text": ""}]})
            elif msg.role == "tool":
                self._append_user_parts(
                    contents,
                    [
                        {
                            "functionResponse": {
                                "name": msg.name or "tool",
                                "response": {"result": msg.content},
                            }
                        }
                    ],
                )
            else:
                parts = []
                if msg.content:
                    parts.append({"text": msg.content})
                for att in msg.attachments:
                    if att.data_base64 is not None:
                        parts.append({"inlineData": {"mimeType": att.media_type, "data": att.data_base64}})
                    elif att.url is not None:
                        parts.append({"fileData": {"mimeType": att.media_type, "fileUri": att.url}})
                self._append_user_parts(contents, parts or [{"text": msg.content}])

        payload: dict[str, Any] = {"contents": contents}
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        if tools:
            payload["tools"] = [{"functionDeclarations": [t.to_gemini_schema() for t in tools]}]
        return payload

    @staticmethod
    def _error_status(err: Any) -> int:
        if isinstance(err, dict):
            code = err.get("code")
            if isinstance(code, int) and 100 <= code <= 599:
                return code
        return 500

    def parse_response(self, data: dict[str, Any]) -> ModelResponse:
        if data.get("error"):
            err = data["error"]
            raise ProviderHTTPError(
                self._error_status(err),
                f"{self.base_url}/models/{self.model}:generateContent",
                str(err),
            )
        cand = (data.get("candidates") or [{}])[0]
        parts = cand.get("content", {}).get("parts", [])
        texts: list[str] = []
        tool_calls: list[ToolCall] = []

        for part in parts:
            if "text" in part:
                texts.append(part["text"])
            elif "functionCall" in part:
                fc = part["functionCall"]
                metadata: dict[str, Any] = {}
                if part.get("thoughtSignature"):
                    metadata["thought_signature"] = part["thoughtSignature"]
                tool_calls.append(
                    ToolCall(
                        id=fc.get("id") or f"gemini_call_{len(tool_calls) + 1}",
                        name=fc["name"],
                        arguments=fc.get("args") or {},
                        metadata=metadata,
                    )
                )

        usage_raw = data.get("usageMetadata") or {}
        return ModelResponse(
            content="\n".join(texts).strip(),
            tool_calls=tool_calls,
            usage=Usage(
                prompt_tokens=int(usage_raw.get("promptTokenCount", 0)),
                completion_tokens=int(usage_raw.get("candidatesTokenCount", 0)),
                total_tokens=int(usage_raw.get("totalTokenCount", 0)),
            ),
            finish_reason=cand.get("finishReason") or "STOP",
            raw=data,
        )

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["x-goog-api-key"] = self.api_key
        return headers

    def generate(self, messages: list[Message], tools: list[ToolSpec]) -> ModelResponse:
        url = f"{self.base_url}/models/{self.model}:generateContent"
        payload = self.build_payload(messages, tools)
        data = self.http_post(url, payload, self._headers(), self.timeout_s)
        return self.parse_response(data)

    def generate_stream(self, messages: list[Message], tools: list[ToolSpec]) -> Iterator[str | ModelResponse]:
        url = f"{self.base_url}/models/{self.model}:streamGenerateContent?alt=sse"
        payload = self.build_payload(messages, tools)

        texts: list[str] = []
        tool_calls: list[ToolCall] = []
        usage = Usage()
        finish_reason = "STOP"

        for _event_name, raw_data in self.http_stream(url, payload, self._headers(), self.timeout_s):
            stripped = raw_data.strip()
            if not stripped or stripped == "[DONE]":
                continue
            chunk = json.loads(stripped)
            if chunk.get("error"):
                err = chunk["error"]
                raise ProviderHTTPError(self._error_status(err), url, str(err))
            if chunk.get("usageMetadata"):
                u = chunk["usageMetadata"]
                usage = Usage(
                    prompt_tokens=int(u.get("promptTokenCount", 0)),
                    completion_tokens=int(u.get("candidatesTokenCount", 0)),
                    total_tokens=int(u.get("totalTokenCount", 0)),
                )
            cand = (chunk.get("candidates") or [{}])[0]
            if cand.get("finishReason"):
                finish_reason = str(cand["finishReason"])
            for part in cand.get("content", {}).get("parts", []):
                if part.get("text"):
                    piece = str(part["text"])
                    texts.append(piece)
                    yield piece
                elif "functionCall" in part:
                    fc = part["functionCall"]
                    metadata: dict[str, Any] = {}
                    if part.get("thoughtSignature"):
                        metadata["thought_signature"] = part["thoughtSignature"]
                    tool_calls.append(
                        ToolCall(
                            id=fc.get("id") or f"gemini_call_{len(tool_calls) + 1}",
                            name=fc["name"],
                            arguments=fc.get("args") or {},
                            metadata=metadata,
                        )
                    )

        yield ModelResponse(
            content="".join(texts).strip(),
            tool_calls=tool_calls,
            usage=usage,
            finish_reason=finish_reason,
        )
