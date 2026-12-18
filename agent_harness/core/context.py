"""Conversation context manager with budget trimming and optional compaction."""

from __future__ import annotations

from typing import Any, Callable

from .types import Message


def estimate_tokens(text: str) -> int:
    """Fast heuristic token estimator (~3 chars per token across mixed EN/ZH)."""
    if not text:
        return 0
    return max(1, len(text) // 3)


def summarize_messages(messages: list[Message], max_chars: int = 1200) -> str:
    """Zero-LLM deterministic summary of dropped conversation turns."""
    lines: list[str] = []
    for msg in messages:
        if msg.role == "assistant" and msg.tool_calls:
            calls = ", ".join(tc.name for tc in msg.tool_calls)
            snippet = msg.content.replace("\n", " ")[:120]
            lines.append(f"- assistant called [{calls}]" + (f": {snippet}" if snippet else ""))
        elif msg.role == "tool":
            snippet = msg.content.replace("\n", " ")[:140]
            lines.append(f"- tool({msg.name or 'tool'}): {snippet}")
        else:
            snippet = msg.content.replace("\n", " ")[:160]
            lines.append(f"- {msg.role}: {snippet}")
    joined = "\n".join(lines)
    if len(joined) > max_chars:
        return joined[: max(0, max_chars - 3)] + "..."
    return joined


def make_llm_compactor(provider: Any, max_chars: int = 1200) -> Callable[[list[Message]], str]:
    """Create a compactor callback that asks an LLM provider to summarize dropped turns."""

    def _compact(messages: list[Message]) -> str:
        transcript = summarize_messages(messages, max_chars=4000)
        prompt = [
            Message(role="system", content="Summarize the following earlier agent turns concisely, preserving key facts, IDs, file paths, and decisions."),
            Message(role="user", content=transcript),
        ]
        resp = provider.generate(prompt, [])
        text = resp.content.strip() or transcript
        return text[:max_chars]

    return _compact


class ContextManager:
    """Maintains system prompt + initial user task and trims/compacts middle turns when over token budget."""

    def __init__(
        self,
        system_prompt: str,
        max_tokens: int = 12000,
        initial_messages: list[Message] | None = None,
        *,
        compactor: Callable[[list[Message]], str] | None = None,
    ) -> None:
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self.compactor = compactor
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
        dropped: list[Message] = []

        while len(self._messages) > protected_end + 2 and self.current_token_estimate() > self.max_tokens:
            drop_idx = protected_end + 1
            removed = self._messages.pop(drop_idx)
            dropped.append(removed)
            # If we removed an assistant message with tool calls, drop its tool outputs atomically
            if removed.role == "assistant" and removed.tool_calls:
                while len(self._messages) > protected_end + 1 and self._messages[drop_idx].role == "tool":
                    dropped.append(self._messages.pop(drop_idx))
            # Never leave an orphaned tool message at the trim boundary
            while len(self._messages) > protected_end + 1 and self._messages[drop_idx].role == "tool":
                dropped.append(self._messages.pop(drop_idx))

        if self.compactor is not None and dropped:
            summary = self.compactor(dropped).strip()
            if summary:
                marker = "[Compacted History]"
                compacted_msg = Message(role="user", content=f"{marker}\n{summary}")
                insert_idx = protected_end + 1
                if insert_idx < len(self._messages) and self._messages[insert_idx].content.startswith(marker):
                    self._messages[insert_idx] = compacted_msg
                else:
                    self._messages.insert(insert_idx, compacted_msg)
