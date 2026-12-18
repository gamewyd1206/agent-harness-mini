"""Lightweight JSONL session persistence for multi-turn conversations."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import uuid

from .types import Message


@dataclass
class Session:
    """Stores non-system conversation history and optionally persists it as JSONL."""

    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    branch: str = "general"
    messages: list[Message] = field(default_factory=list)
    path: Path | None = None

    def history(self) -> list[Message]:
        """Return a copy of non-system messages for seeding ContextManager."""
        return [msg for msg in self.messages if msg.role != "system"]

    def update(self, messages: list[Message]) -> None:
        """Replace stored conversation history from a ContextManager snapshot and auto-save if bound."""
        self.messages = [msg for msg in messages if msg.role != "system"]
        if self.path is not None:
            self.save(self.path)

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path is not None else self.path
        if target is None:
            raise ValueError("Session.save() requires a path or Session.path to be set.")
        target.parent.mkdir(parents=True, exist_ok=True)
        self.path = target

        lines = [
            json.dumps(
                {"type": "meta", "session_id": self.session_id, "branch": self.branch},
                ensure_ascii=False,
            )
        ]
        for msg in self.history():
            lines.append(
                json.dumps(
                    {"type": "message", "message": msg.to_dict()},
                    ensure_ascii=False,
                )
            )
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "Session":
        target = Path(path)
        session_id = target.stem or uuid.uuid4().hex[:12]
        branch = "general"
        messages: list[Message] = []

        with target.open("r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                entry = json.loads(line)
                if entry.get("type") == "meta":
                    session_id = entry.get("session_id") or session_id
                    branch = entry.get("branch") or branch
                elif entry.get("type") == "message" and isinstance(entry.get("message"), dict):
                    messages.append(Message.from_dict(entry["message"]))

        return cls(session_id=session_id, branch=branch, messages=messages, path=target)
