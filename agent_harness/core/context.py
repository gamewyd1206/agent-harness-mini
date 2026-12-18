"""Conversation context manager with lightweight budget trimming."""

from __future__ import annotations

from .types import Message


def estimate_tokens(text: str) -> int:
    """Fast heuristic token estimator (~3 chars per token across mixed EN/ZH)."""
    if not text:
        return 0
    return max(1, len(text) // 3)


class ContextManager:
    """Maintains system prompt and trims oldest turns when over token budget."""

    def __init__(self, system_prompt: str, max_tokens: int = 12000) -> None:
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self._messages: list[Message] = [Message(role="system", content=system_prompt)]

    def add(self, message: Message) -> None:
        self._messages.append(message)
        self.trim()

    def messages(self) -> list[Message]:
        return list(self._messages)

    def current_token_estimate(self) -> int:
        total = 0
        for msg in self._messages:
            total += estimate_tokens(msg.content) + 6
            for tc in msg.tool_calls:
                total += estimate_tokens(tc.name) + estimate_tokens(str(tc.arguments))
        return total

    def trim(self) -> None:
        """Drop oldest non-system messages while keeping the latest user/tool state intact."""
        while len(self._messages) > 2 and self.current_token_estimate() > self.max_tokens:
            # Always keep index 0 (system prompt)
            removed = self._messages.pop(1)
            # If we removed an assistant message with tool calls, also drop orphaned tool outputs
            if removed.role == "assistant" and removed.tool_calls:
                while len(self._messages) > 2 and self._messages[1].role == "tool":
                    self._messages.pop(1)
