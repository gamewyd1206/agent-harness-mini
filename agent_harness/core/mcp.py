"""Zero-dependency cross-platform JSON-RPC 2.0 stdio MCP client."""

from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import subprocess
import threading
from typing import Any

from .tools import ToolSpec


class StdioMCPClient:
    """Connects to a local MCP server over stdio and adapts its tools into ToolSpec objects."""

    def __init__(
        self,
        command: list[str],
        *,
        env: dict[str, str] | None = None,
        cwd: str | Path | None = None,
        timeout_s: float = 15.0,
        client_name: str = "agent-harness-mini",
        client_version: str | None = None,
    ) -> None:
        if not command:
            raise ValueError("StdioMCPClient requires a non-empty command list.")
        if client_version is None:
            from .. import __version__

            client_version = __version__
        self.command = list(command)
        self.env = env
        self.cwd = str(cwd) if cwd is not None else None
        self.timeout_s = timeout_s
        self.client_name = client_name
        self.client_version = client_version

        self._proc: subprocess.Popen[str] | None = None
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._reader_thread: threading.Thread | None = None
        self._req_lock = threading.Lock()
        self._next_id = 0
        self.server_info: dict[str, Any] = {}

    def __enter__(self) -> "StdioMCPClient":
        self.start()
        self.initialize()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def start(self) -> None:
        if self._proc is not None:
            return
        merged_env = os.environ.copy()
        if self.env:
            merged_env.update(self.env)

        self._queue = queue.Queue()
        self._proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=self.cwd,
            env=merged_env,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        stdout = self._proc.stdout
        if stdout is None:
            raise RuntimeError("MCP server stdout pipe unavailable.")

        def _read_stdout() -> None:
            try:
                for raw_line in stdout:
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        self._queue.put(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            finally:
                self._queue.put(None)

        self._reader_thread = threading.Thread(target=_read_stdout, daemon=True)
        self._reader_thread.start()

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("MCP client is not started.")
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()

    def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._proc is None or self._proc.stdin is None:
            self.start()
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("MCP server stdin pipe unavailable.")

        with self._req_lock:
            self._next_id += 1
            req_id = self._next_id
            payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
            if params is not None:
                payload["params"] = params
            self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()

            while True:
                try:
                    msg = self._queue.get(timeout=self.timeout_s)
                except queue.Empty as exc:
                    raise TimeoutError(f"MCP request '{method}' timed out after {self.timeout_s}s.") from exc

                if msg is None:
                    stderr_snippet = ""
                    if self._proc.stderr is not None:
                        try:
                            stderr_snippet = self._proc.stderr.read()[:500].strip()
                        except Exception:
                            pass
                    detail = f" ({stderr_snippet})" if stderr_snippet else ""
                    raise RuntimeError(f"MCP server closed stdout unexpectedly while waiting for '{method}'{detail}.")

                if msg.get("id") != req_id:
                    # Ignore notifications or mismatched responses
                    continue

                if "error" in msg and msg["error"] is not None:
                    err = msg["error"]
                    raise RuntimeError(f"MCP error {err.get('code')}: {err.get('message')}")
                return dict(msg.get("result") or {})

    def initialize(self) -> dict[str, Any]:
        result = self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": self.client_name, "version": self.client_version},
            },
        )
        self.server_info = result
        self._notify("notifications/initialized", {})
        return result

    def list_tools(self) -> list[dict[str, Any]]:
        result = self._request("tools/list", {})
        tools = result.get("tools") or []
        return list(tools)

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        result = self._request("tools/call", {"name": name, "arguments": arguments or {}})
        blocks = result.get("content") or []
        texts: list[str] = []
        for item in blocks:
            if isinstance(item, dict) and item.get("type") == "text":
                texts.append(str(item.get("text", "")))
            elif isinstance(item, dict):
                texts.append(json.dumps(item, ensure_ascii=False))
            else:
                texts.append(str(item))
        rendered = "\n".join(texts) if texts else json.dumps(result, ensure_ascii=False)
        if result.get("isError"):
            raise RuntimeError(rendered or f"MCP tool '{name}' returned isError=True.")
        return rendered

    def to_tool_specs(
        self,
        *,
        prefix: str = "",
        dangerous_tools: set[str] | None = None,
        timeout_s: float | None = None,
    ) -> list[ToolSpec]:
        dangerous_set = dangerous_tools or set()
        specs: list[ToolSpec] = []
        for entry in self.list_tools():
            raw_name = str(entry["name"])
            exposed_name = f"{prefix}{raw_name}"
            desc = str(entry.get("description") or f"MCP tool {raw_name}")
            schema = entry.get("inputSchema") or {"type": "object", "properties": {}, "required": []}
            required_keys = list(schema.get("required") or [])
            is_dangerous = raw_name in dangerous_set or exposed_name in dangerous_set

            def _make_caller(target_name: str, req_keys: list[str]):
                def _caller(**kwargs: Any) -> str:
                    missing = [k for k in req_keys if k not in kwargs]
                    if missing:
                        raise ValueError(f"missing required argument(s): {', '.join(missing)}")
                    return self.call_tool(target_name, kwargs)

                return _caller

            specs.append(
                ToolSpec(
                    name=exposed_name,
                    description=desc,
                    parameters=dict(schema),
                    func=_make_caller(raw_name, required_keys),
                    dangerous=is_dangerous,
                    timeout_s=timeout_s or self.timeout_s,
                )
            )
        return specs

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
