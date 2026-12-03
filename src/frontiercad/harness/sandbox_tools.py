"""Host-side access to the tool server running inside a sandbox."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from frontiercad.sandbox.base import TOOL_CLIENT_COMMAND, SandboxBackend, SandboxError

REQUEST_DIR = "/tmp"  # noqa: S108 - a path inside the sandbox container
REQUEST_NAME = "frontiercad-tool-request.json"
# Longer than the slowest tool: an analysis may take ten minutes.
CALL_TIMEOUT_S = 1260.0


class ToolSpec(BaseModel):
    """A tool as advertised by the tool server."""

    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    input_schema: dict[str, JsonValue]


class _ToolListing(BaseModel):
    tools: tuple[ToolSpec, ...]


class ContentBlock(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["text", "image"]
    text: str = ""
    mime_type: str = ""
    data: str = ""


class ToolCallResult(BaseModel):
    """The content blocks a tool call returned."""

    model_config = ConfigDict(frozen=True)

    is_error: bool
    content: tuple[ContentBlock, ...]

    @property
    def text(self) -> str:
        return "\n".join(block.text for block in self.content if block.type == "text")

    @property
    def images(self) -> tuple[ContentBlock, ...]:
        return tuple(block for block in self.content if block.type == "image")


class SandboxToolClient:
    """Calls the sandbox's MCP tool server through the in-sandbox command-line client."""

    def __init__(self, sandbox: SandboxBackend) -> None:
        self._sandbox = sandbox

    def list_tools(self) -> tuple[ToolSpec, ...]:
        result = self._sandbox.exec([*TOOL_CLIENT_COMMAND, "list"], timeout_s=CALL_TIMEOUT_S)
        if result.exit_code != 0:
            raise SandboxError(f"cannot list sandbox tools: {result.stderr[-500:]}")
        try:
            return _ToolListing.model_validate_json(self._last_line(result.stdout)).tools
        except ValidationError as exc:
            raise SandboxError(f"unreadable tool listing: {exc}") from exc

    def call(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallResult:
        with tempfile.TemporaryDirectory(prefix="frontiercad-call-") as scratch:
            request = Path(scratch) / REQUEST_NAME
            request.write_text(json.dumps({"name": name, "arguments": arguments}), "utf-8")
            self._sandbox.copy_in(request, REQUEST_DIR)
        result = self._sandbox.exec(
            [*TOOL_CLIENT_COMMAND, "call", "--request-file", f"{REQUEST_DIR}/{REQUEST_NAME}"],
            timeout_s=CALL_TIMEOUT_S,
        )
        if result.timed_out:
            return self.failure(f"tool call {name} timed out")
        if result.exit_code != 0:
            return self.failure(f"tool call {name} failed: {result.stderr[-500:]}")
        try:
            return ToolCallResult.model_validate_json(self._last_line(result.stdout))
        except ValidationError as exc:
            return self.failure(f"tool call {name} returned unreadable output: {exc}")

    @staticmethod
    def _last_line(stdout: str) -> str:
        lines = stdout.strip().splitlines()
        return lines[-1] if lines else ""

    @staticmethod
    def failure(message: str) -> ToolCallResult:
        return ToolCallResult(is_error=True, content=(ContentBlock(type="text", text=message),))
