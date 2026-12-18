"""Conversation context manager with lightweight budget trimming."""

from __future__ import annotations

from .types import Message


def estimate_tokens(text: str) -> int:
    """Fast heuristic token estimator (~3 chars per token across mixed EN/ZH)."""
    if not text:
        return 0
    return max(1, len(text) // 3)


class ContextManager:
    """Maintains system prompt + initial user task and trims middle turns when over token budget."""

    def __init__(
        self,
        system_prompt: str,
        max_tokens: int = 12000,
        initial_messages: list[Message] | None = None,
    ) -> None:
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self._messages: list[Message] = [Message(role="system", content=system_prompt)]
        if initial_messages:
            for msg in initial_messages:
                if msg.role != "system":
                    self._messages.append(msg)
            self.trim()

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
        """Drop oldest middle turns while keeping system prompt, first user prompt, and latest turn intact."""
        first_user_idx = next((i for i, m in enumerate(self._messages) if m.role == "user"), None)
        protected_end = first_user_idx if first_user_idx is not None else 0

        while len(self._messages) > protected_end + 2 and self.current_token_estimate() > self.max_tokens:
            drop_idx = protected_end + 1
            removed = self._messages.pop(drop_idx)
            # If we removed an assistant message with tool calls, drop its tool outputs atomically
            if removed.role == "assistant" and removed.tool_calls:
                while len(self._messages) > protected_end + 1 and self._messages[drop_idx].role == "tool":
                    self._messages.pop(drop_idx)
            # Never leave an orphaned tool message at the trim boundary
            while len(self._messages) > protected_end + 1 and self._messages[drop_idx].role == "tool":
                self._messages.pop(drop_idx)
