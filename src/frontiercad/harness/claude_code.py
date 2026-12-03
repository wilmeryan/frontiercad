"""ClaudeCodeHarness: runs ``claude -p`` inside the sandbox against the MCP tool server."""

from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from frontiercad.harness.base import (
    AgentHarness,
    FatalHarnessError,
    StopReason,
    TokenUsage,
    ToolCall,
    Trajectory,
    TrajectoryStep,
)
from frontiercad.harness.prompt import StandardPrompt
from frontiercad.sandbox.base import AGENT_WORKDIR, ExecUser, SandboxBackend
from frontiercad.tasks.models import Task

TOKEN_ENV = "CLAUDE_CODE_OAUTH_TOKEN"  # noqa: S105 - the name of a variable, not a secret
# Optional: a directory in which the raw stream of every run is kept, for post-mortems.
KEEP_STREAM_ENV = "FRONTIERCAD_KEEP_STREAM"
MCP_SERVER_NAME = "frontiercad"
MCP_URL = "http://127.0.0.1:8765/mcp"
MODEL_API_ENDPOINT = "api.anthropic.com:443"

# Claude Code exposes MCP tools under prefixed names; say so, to save the agent a turn.
TOOL_NAMING_NOTE = (
    "\nNote: in this session each tool is named mcp__{server}__<tool>, "
    "for example mcp__{server}__run_code.\n"
)


class _Usage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    def to_token_usage(self) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cache_read_input_tokens=self.cache_read_input_tokens,
            cache_creation_input_tokens=self.cache_creation_input_tokens,
        )


class _Block(BaseModel):
    """A content block of a stream-json message (text, thinking, tool_use, tool_result, image)."""

    model_config = ConfigDict(extra="ignore")

    type: str
    text: str = ""
    id: str = ""
    name: str = ""
    input: dict[str, JsonValue] = {}
    tool_use_id: str = ""
    is_error: bool = False
    content: str | list[_Block] = ""


class _Message(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = ""
    content: str | list[_Block] = ""
    usage: _Usage = _Usage()


class _Event(BaseModel):
    """One line of ``claude -p --output-format stream-json`` output."""

    model_config = ConfigDict(extra="ignore")

    type: str
    subtype: str = ""
    message: _Message | None = None
    # assistant events that report an API failure
    error: str | None = None
    api_error_status: int | None = None
    # system/init
    model: str = ""
    tools: list[str] = []
    mcp_servers: list[dict[str, JsonValue]] = []
    claude_code_version: str = ""
    # result
    is_error: bool = False
    num_turns: int = 0
    result: str = ""
    usage: _Usage | None = None
    terminal_reason: str = ""


class StreamJsonParser:
    """Turns Claude Code stream-json output into a :class:`Trajectory`."""

    def parse(self, stdout: str, *, timed_out: bool = False) -> Trajectory:
        """Parse the stream. Raises :class:`FatalHarnessError` if it ended on an API
        failure (authentication, usage limit, or any other API error)."""
        events = self._events(stdout)
        steps: list[TrajectoryStep] = []
        metadata: dict[str, JsonValue] = {}
        summed: dict[str, TokenUsage] = {}
        result: _Event | None = None

        for event in events:
            if event.type == "system" and event.subtype == "init":
                metadata = {
                    "claude_code_version": event.claude_code_version,
                    "resolved_model": event.model,
                    "tools": list(event.tools),
                    "mcp_servers": list(event.mcp_servers),
                }
            elif event.type == "assistant" and event.message is not None:
                if event.error is not None:
                    raise FatalHarnessError(
                        f"Claude Code API failure ({event.error}, HTTP {event.api_error_status}): "
                        f"{self._text(event.message.content)}"
                    )
                summed[event.message.id] = event.message.usage.to_token_usage()
                steps.append(self._assistant_step(event.message))
            elif event.type == "user" and event.message is not None:
                steps.extend(self._user_steps(event.message))
            elif event.type == "result":
                result = event

        if result is not None and result.is_error and result.terminal_reason == "api_error":
            raise FatalHarnessError(f"Claude Code API failure: {result.result}")

        if result is not None and result.usage is not None:
            usage = result.usage.to_token_usage()
        else:
            usage = sum(summed.values(), TokenUsage())
        turns = result.num_turns if result is not None else len(summed)

        error: str | None = None
        if timed_out:
            stop_reason = StopReason.TIMEOUT
            error = "the sandbox wall-clock limit ended the session"
        elif result is None:
            stop_reason = StopReason.ERROR
            error = "claude exited without a result event"
        elif result.subtype == "success" and not result.is_error:
            stop_reason = StopReason.COMPLETED
        elif result.subtype == "error_max_turns":
            stop_reason = StopReason.MAX_TURNS
        else:
            stop_reason = StopReason.ERROR
            error = f"{result.subtype}: {result.result}".strip(": ")
        return Trajectory(
            steps=tuple(steps),
            usage=usage,
            turns=turns,
            stop_reason=stop_reason,
            error=error,
            metadata=metadata,
        )

    @staticmethod
    def _events(stdout: str) -> list[_Event]:
        events: list[_Event] = []
        for line in stdout.splitlines():
            if not line.startswith("{"):
                continue
            try:
                events.append(_Event.model_validate_json(line))
            except ValidationError:
                continue
        return events

    @classmethod
    def _text(cls, content: str | list[_Block]) -> str:
        if isinstance(content, str):
            return content
        return "\n".join(block.text for block in content if block.type == "text")

    @classmethod
    def _assistant_step(cls, message: _Message) -> TrajectoryStep:
        blocks = message.content if isinstance(message.content, list) else []
        calls = tuple(
            ToolCall(id=b.id, name=b.name, arguments=b.input)
            for b in blocks
            if b.type == "tool_use"
        )
        return TrajectoryStep(role="assistant", text=cls._text(message.content), tool_calls=calls)

    @classmethod
    def _user_steps(cls, message: _Message) -> list[TrajectoryStep]:
        if isinstance(message.content, str):
            return [TrajectoryStep(role="user", text=message.content)]
        steps: list[TrajectoryStep] = []
        for block in message.content:
            if block.type == "tool_result":
                inner = block.content if isinstance(block.content, list) else []
                steps.append(
                    TrajectoryStep(
                        role="tool",
                        text=cls._text(block.content),
                        tool_call_id=block.tool_use_id,
                        is_error=block.is_error,
                        image_count=sum(1 for b in inner if b.type == "image"),
                    )
                )
            elif block.type == "text":
                steps.append(TrajectoryStep(role="user", text=block.text))
        return steps


class ClaudeCodeHarness(AgentHarness):
    """Runs Claude Code non-interactively inside the sandbox.

    Claude Code is started in an empty working directory with every built-in tool
    removed, no user or project settings, and only the sandbox's MCP tool server.
    It authenticates with the ``CLAUDE_CODE_OAUTH_TOKEN`` environment variable of the
    host process, which is handed to the ``claude`` process alone at the moment it
    starts and is never written anywhere.

    Claude Code has no output-token cap; the task's budget is stated in the prompt
    and whether it was exceeded is recorded in the trajectory metadata.
    """

    @property
    def name(self) -> str:
        return "claude-code"

    def egress_allowlist(self) -> tuple[str, ...]:
        return (MODEL_API_ENDPOINT,)

    def secret_env_names(self) -> tuple[str, ...]:
        return (TOKEN_ENV,)

    def prompt(self, task: Task) -> str:
        """The standard prompt plus a note on how Claude Code names the tools."""
        return StandardPrompt.single_message(task, self.turn_limit(task)) + TOOL_NAMING_NOTE.format(
            server=MCP_SERVER_NAME
        )

    def command(self, task: Task) -> list[str]:
        """The ``claude`` command line for ``task``."""
        max_turns = self.turn_limit(task)
        mcp_config = {"mcpServers": {MCP_SERVER_NAME: {"type": "http", "url": MCP_URL}}}
        allowed = ",".join(f"mcp__{MCP_SERVER_NAME}__{tool}" for tool in task.tool_allowlist)
        command = [
            "claude",
            "-p",
            self.prompt(task),
            "--output-format",
            "stream-json",
            "--verbose",
            "--model",
            self.config.model,
            "--max-turns",
            str(max_turns),
            "--mcp-config",
            json.dumps(mcp_config),
            "--strict-mcp-config",
            # No built-in tools at all: the agent works only through the MCP server.
            "--tools",
            "",
            "--allowedTools",
            allowed,
            "--permission-mode",
            "dontAsk",
            # No user, project or local settings.
            "--setting-sources",
            "",
            "--disable-slash-commands",
            "--no-session-persistence",
        ]
        if self.config.effort is not None:
            command += ["--effort", self.config.effort]
        return command

    def run(self, task: Task, sandbox: SandboxBackend) -> Trajectory:
        token = os.environ.get(TOKEN_ENV, "")
        if not token:
            raise FatalHarnessError(f"authentication: {TOKEN_ENV} is not set in the environment")
        result = sandbox.exec(
            self.command(task),
            user=ExecUser.AGENT,
            workdir=AGENT_WORKDIR,
            env={
                TOKEN_ENV: token,
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                "DISABLE_AUTOUPDATER": "1",
                # Each tool has a time limit of its own; an analysis is silent for minutes.
                "CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT": "0",
            },
        )
        keep = os.environ.get(KEEP_STREAM_ENV, "")
        if keep:
            # Written before parsing: a stream that ends on an API failure is otherwise lost.
            Path(keep).mkdir(parents=True, exist_ok=True)
            (Path(keep) / f"{task.id}.stream.jsonl").write_text(result.stdout)
        trajectory = StreamJsonParser().parse(result.stdout, timed_out=result.timed_out)
        metadata = trajectory.metadata | {
            "exit_code": result.exit_code,
            "output_token_budget_exceeded": trajectory.usage.output_tokens > task.max_output_tokens,
        }
        if trajectory.stop_reason is StopReason.ERROR and result.stderr.strip():
            metadata["stderr_tail"] = result.stderr[-2000:]
        return trajectory.model_copy(update={"metadata": metadata})
