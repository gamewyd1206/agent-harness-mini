"""Native Google Gemini generateContent REST adapter."""

from __future__ import annotations

import os
from typing import Any, Callable

from ..core.tools import ToolSpec
from ..core.types import Message, ModelResponse, ToolCall, Usage
from .base import BaseProvider, post_json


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
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.http_post = http_post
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
                self._append_user_parts(contents, [{"text": msg.content}])

        payload: dict[str, Any] = {"contents": contents}
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        if tools:
            payload["tools"] = [{"functionDeclarations": [t.to_gemini_schema() for t in tools]}]
        return payload

    def parse_response(self, data: dict[str, Any]) -> ModelResponse:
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

    def generate(self, messages: list[Message], tools: list[ToolSpec]) -> ModelResponse:
        url = f"{self.base_url}/models/{self.model}:generateContent?key={self.api_key}"
        headers = {"Content-Type": "application/json"}
        payload = self.build_payload(messages, tools)
        data = self.http_post(url, payload, headers, self.timeout_s)
        return self.parse_response(data)
