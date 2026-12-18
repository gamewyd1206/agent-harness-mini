"""Deterministic mock provider for offline demos, unit tests, and CI."""

from __future__ import annotations

from typing import Iterator

from ..core.tools import ToolSpec
from ..core.types import Message, ModelResponse, ToolCall, Usage
from .base import BaseProvider


class MockProvider(BaseProvider):
    """Plays back scripted responses or runs a smart branch-aware demo script."""

    def __init__(self, scripted_responses: list[ModelResponse] | None = None) -> None:
        self._script = list(scripted_responses or [])
        self._index = 0
        self.name = "mock:demo"

    def generate(self, messages: list[Message], tools: list[ToolSpec]) -> ModelResponse:
        if self._script:
            idx = min(self._index, len(self._script) - 1)
            self._index += 1
            return self._script[idx]

        # Smart fallback demo: if no tool has been called yet, invoke the first relevant tool once
        has_tool_result = any(m.role == "tool" for m in messages)
        user_msg = next((m.content for m in reversed(messages) if m.role == "user"), "")
        tool_names = {t.name for t in tools}

        if not has_tool_result:
            if "calculate" in tool_names:
                return ModelResponse(
                    tool_calls=[ToolCall(id="call_1", name="calculate", arguments={"expression": "24 * 7"})],
                    usage=Usage(prompt_tokens=40, completion_tokens=15, total_tokens=55),
                )
            if "list_files" in tool_names:
                return ModelResponse(
                    tool_calls=[ToolCall(id="call_1", name="list_files", arguments={"directory": "."})],
                    usage=Usage(prompt_tokens=40, completion_tokens=15, total_tokens=55),
                )
            if "check_contrast" in tool_names:
                return ModelResponse(
                    tool_calls=[
                        ToolCall(
                            id="call_1",
                            name="check_contrast",
                            arguments={"foreground": "#1E293B", "background": "#F8FAFC"},
                        )
                    ],
                    usage=Usage(prompt_tokens=40, completion_tokens=15, total_tokens=55),
                )
            if "add_story_beat" in tool_names:
                return ModelResponse(
                    tool_calls=[
                        ToolCall(
                            id="call_1",
                            name="add_story_beat",
                            arguments={"title": "Inciting Incident", "summary": f"Sparked by: {user_msg[:60]}"},
                        )
                    ],
                    usage=Usage(prompt_tokens=40, completion_tokens=15, total_tokens=55),
                )
            if "add_source_note" in tool_names:
                return ModelResponse(
                    tool_calls=[
                        ToolCall(
                            id="call_1",
                            name="add_source_note",
                            arguments={
                                "source_id": "S1",
                                "title": "Primary Baseline Note",
                                "finding": f"Key observation for: {user_msg[:60]}",
                            },
                        )
                    ],
                    usage=Usage(prompt_tokens=40, completion_tokens=15, total_tokens=55),
                )

        last_tool = next((m.content for m in reversed(messages) if m.role == "tool"), "")
        return ModelResponse(
            content=f"[Mock Final Answer] Completed task '{user_msg}'. Tool output observed: {last_tool[:180]}",
            usage=Usage(prompt_tokens=80, completion_tokens=30, total_tokens=110),
        )

    def generate_stream(self, messages: list[Message], tools: list[ToolSpec]) -> Iterator[str | ModelResponse]:
        resp = self.generate(messages, tools)
        if resp.content:
            for i in range(0, len(resp.content), 16):
                yield resp.content[i : i + 16]
        yield resp
