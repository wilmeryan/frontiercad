from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import litellm
import pytest
from litellm.exceptions import AuthenticationError
from pydantic import ValidationError

from frontiercad.harness import (
    AgentHarness,
    FatalHarnessError,
    HarnessConfig,
    StandardPrompt,
    StopReason,
    TokenUsage,
    ToolCall,
    Trajectory,
    TrajectoryStep,
)
from frontiercad.harness.api import (
    ApiHarness,
    ApiHarnessConfig,
    ChatClient,
    ChatRequest,
    ChatResponse,
    ChatToolCall,
    LiteLLMClient,
)
from frontiercad.harness.claude_code import TOKEN_ENV, ClaudeCodeHarness, StreamJsonParser
from frontiercad.harness.sandbox_tools import (
    ContentBlock,
    SandboxToolClient,
    ToolCallResult,
    ToolSpec,
)
from frontiercad.sandbox.base import AGENT_WORKDIR, ExecResult, ExecUser
from frontiercad.tasks.models import Task
from frontiercad.tasks.sources import TaskSource
from frontiercad.verifiers.grader import Grader
from tests.conftest import SAMPLE_TASK_ID, SAMPLES_DIR
from tests.fakes import FakeSandbox

FAKE_TOKEN = "sk-ant-oat01-THIS-IS-A-FAKE-TOKEN-0123456789"


@pytest.fixture
def task(sample_source: TaskSource) -> Task:
    return sample_source.load_task(SAMPLE_TASK_ID)


def started_sandbox(tmp_path: Path, task: Task, source: TaskSource) -> FakeSandbox:
    sandbox = FakeSandbox(tmp_path / "sandboxes")
    sandbox.start(task)
    with source.inputs(task.id) as inputs:
        sandbox.copy_in(inputs, "/workspace")
    return sandbox


class TestTrajectoryModels:
    def test_token_usage_adds(self) -> None:
        total = TokenUsage(input_tokens=1, output_tokens=2) + TokenUsage(
            input_tokens=10, output_tokens=20, cache_read_input_tokens=5
        )
        assert total == TokenUsage(input_tokens=11, output_tokens=22, cache_read_input_tokens=5)

    def test_trajectory_round_trips_through_json(self) -> None:
        trajectory = Trajectory(
            steps=(
                TrajectoryStep(
                    role="assistant",
                    text="hi",
                    tool_calls=(ToolCall(id="1", name="measure", arguments={"handle": "h"}),),
                ),
                TrajectoryStep(role="tool", text="{}", tool_call_id="1", image_count=2),
            ),
            usage=TokenUsage(output_tokens=3),
            turns=1,
            stop_reason=StopReason.COMPLETED,
        )
        assert Trajectory.model_validate_json(trajectory.model_dump_json()) == trajectory

    def test_trajectory_schema_has_no_environment_field(self) -> None:
        fields = set(Trajectory.model_fields) | set(TrajectoryStep.model_fields)
        assert not {f for f in fields if "env" in f.lower()}

    def test_harness_config(self) -> None:
        assert HarnessConfig(model="m").effort is None
        with pytest.raises(ValidationError):
            HarnessConfig(model="")
        with pytest.raises(ValidationError):
            HarnessConfig(model="m", max_turns=0)


class TestStandardPrompt:
    def test_hash_is_stable_and_hex(self) -> None:
        assert StandardPrompt.sha256() == StandardPrompt.sha256()
        assert len(StandardPrompt.sha256()) == 64

    def test_instructions_state_the_limits_and_the_deliverable(self, task: Task) -> None:
        text = StandardPrompt.instructions(task, max_turns=7)
        assert "at most 7 turns" in text
        assert f"{task.max_output_tokens} output tokens" in text
        assert "result.step" in text

    def test_a_task_with_the_submit_tool_is_told_to_submit_once(self, task: Task) -> None:
        handed_in_once = task.model_copy(update={"tool_allowlist": ("run_code", "submit")})
        text = StandardPrompt.instructions(handed_in_once, max_turns=7)
        assert "You can submit once" in text
        assert "at most 7 turns" in text
        assert "export_step" not in text
        assert "submit" not in StandardPrompt.instructions(task, max_turns=7)

    def test_a_task_whose_answer_is_a_program_is_told_to_hand_in_a_file(self, task: Task) -> None:
        program = task.model_copy(update={"tool_allowlist": ("run_code", "submit_program")})
        text = StandardPrompt.instructions(program, max_turns=7)
        assert "submit_program with the path of your file" in text
        assert "at most 7 turns" in text
        assert "export_step" not in text

    def test_budget_line(self, task: Task) -> None:
        line = StandardPrompt.budget_line(task, max_turns=7, turns_used=2, tokens_used=345)
        assert line == (
            f"[budget] turns used: 2 of 7. Output tokens used: 345 of {task.max_output_tokens}."
        )

    def test_single_message_contains_instructions_and_task(self, task: Task) -> None:
        text = StandardPrompt.single_message(task, max_turns=7)
        assert task.prompt in text
        assert StandardPrompt.instructions(task, 7) in text


# --------------------------------------------------------------------------- Claude Code


def event(**fields: Any) -> str:
    return json.dumps(fields)


def assistant(message_id: str, content: list[dict[str, Any]], output_tokens: int = 10) -> str:
    return event(
        type="assistant",
        message={
            "id": message_id,
            "role": "assistant",
            "content": content,
            "usage": {"input_tokens": 100, "output_tokens": output_tokens},
        },
    )


INIT = event(
    type="system",
    subtype="init",
    model="claude-test",
    claude_code_version="2.1.321",
    tools=["mcp__frontiercad__run_code", "mcp__frontiercad__export_step"],
    mcp_servers=[{"name": "frontiercad", "status": "connected"}],
)

SUCCESS_STREAM = "\n".join(
    [
        "a stray line that is not JSON",
        INIT,
        assistant(
            "m1",
            [
                {"type": "thinking", "thinking": "plan"},
                {"type": "text", "text": "Building the plate."},
                {
                    "type": "tool_use",
                    "id": "t1",
                    "name": "mcp__frontiercad__run_code",
                    "input": {"code": "x"},
                },
            ],
        ),
        event(
            type="user",
            message={
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "is_error": False,
                        "content": [
                            {"type": "text", "text": '{"ok": true}'},
                            {"type": "image", "source": {"type": "base64", "data": "AAAA"}},
                        ],
                    }
                ],
            },
        ),
        assistant("m2", [{"type": "text", "text": "Exported."}], output_tokens=5),
        event(
            type="result",
            subtype="success",
            is_error=False,
            num_turns=2,
            result="Exported.",
            usage={
                "input_tokens": 200,
                "output_tokens": 15,
                "cache_read_input_tokens": 50,
                "cache_creation_input_tokens": 7,
            },
        ),
    ]
)

AUTH_FAILURE_STREAM = "\n".join(
    [
        INIT,
        event(type="system", subtype="api_retry", attempt=1, error="authentication_failed"),
        event(
            type="assistant",
            error="authentication_failed",
            api_error_status=401,
            message={
                "id": "x",
                "content": [{"type": "text", "text": "Failed to authenticate. API Error: 401"}],
            },
        ),
        event(
            type="result",
            subtype="success",
            is_error=True,
            terminal_reason="api_error",
            api_error_status=401,
            result="Failed to authenticate. API Error: 401",
            num_turns=1,
        ),
    ]
)


class TestStreamJsonParser:
    def test_successful_run(self) -> None:
        trajectory = StreamJsonParser().parse(SUCCESS_STREAM)
        assert trajectory.stop_reason is StopReason.COMPLETED
        assert trajectory.turns == 2
        assert trajectory.usage == TokenUsage(
            input_tokens=200,
            output_tokens=15,
            cache_read_input_tokens=50,
            cache_creation_input_tokens=7,
        )
        assert [step.role for step in trajectory.steps] == ["assistant", "tool", "assistant"]
        first, tool, last = trajectory.steps
        assert first.text == "Building the plate."
        assert first.tool_calls == (
            ToolCall(id="t1", name="mcp__frontiercad__run_code", arguments={"code": "x"}),
        )
        assert (tool.tool_call_id, tool.text, tool.image_count) == ("t1", '{"ok": true}', 1)
        assert last.text == "Exported."
        assert trajectory.metadata["claude_code_version"] == "2.1.321"
        assert trajectory.metadata["resolved_model"] == "claude-test"

    def test_image_payloads_are_not_stored(self) -> None:
        assert "AAAA" not in StreamJsonParser().parse(SUCCESS_STREAM).model_dump_json()

    def test_max_turns(self) -> None:
        stream = "\n".join(
            [INIT, event(type="result", subtype="error_max_turns", is_error=True, num_turns=30)]
        )
        assert StreamJsonParser().parse(stream).stop_reason is StopReason.MAX_TURNS

    def test_other_errors_are_recorded_not_fatal(self) -> None:
        stream = event(type="result", subtype="error_during_execution", is_error=True, result="x")
        trajectory = StreamJsonParser().parse(stream)
        assert trajectory.stop_reason is StopReason.ERROR
        assert trajectory.error == "error_during_execution: x"

    def test_missing_result_and_timeout(self) -> None:
        partial = "\n".join([INIT, assistant("m1", [{"type": "text", "text": "hi"}])])
        assert StreamJsonParser().parse(partial).stop_reason is StopReason.ERROR
        timed_out = StreamJsonParser().parse(partial, timed_out=True)
        assert timed_out.stop_reason is StopReason.TIMEOUT
        assert timed_out.usage.output_tokens == 10
        assert timed_out.turns == 1

    def test_authentication_failure_is_fatal(self) -> None:
        with pytest.raises(FatalHarnessError, match="authentication_failed"):
            StreamJsonParser().parse(AUTH_FAILURE_STREAM)

    def test_usage_limit_is_fatal(self) -> None:
        stream = event(
            type="assistant",
            error="rate_limit",
            api_error_status=429,
            message={"id": "x", "content": [{"type": "text", "text": "Usage limit reached"}]},
        )
        with pytest.raises(FatalHarnessError, match="rate_limit"):
            StreamJsonParser().parse(stream)

    def test_api_error_result_is_fatal(self) -> None:
        stream = event(
            type="result",
            subtype="success",
            is_error=True,
            terminal_reason="api_error",
            result="529",
        )
        with pytest.raises(FatalHarnessError, match="529"):
            StreamJsonParser().parse(stream)


class TestClaudeCodeHarness:
    def harness(self, **overrides: Any) -> ClaudeCodeHarness:
        return ClaudeCodeHarness(HarnessConfig(model="claude-test", **overrides))

    def test_identity(self) -> None:
        harness = self.harness()
        assert isinstance(harness, AgentHarness)
        assert harness.name == "claude-code"
        assert harness.egress_allowlist() == ("api.anthropic.com:443",)
        assert harness.secret_env_names() == (TOKEN_ENV,)

    def test_command_flags(self, task: Task) -> None:
        command = self.harness(effort="high").command(task)
        assert command[:2] == ["claude", "-p"]
        assert command[2] == self.harness().prompt(task)
        assert command[2].startswith(StandardPrompt.single_message(task, task.max_turns))
        assert "mcp__frontiercad__run_code" in command[2]
        assert "--bare" not in command

        def value(flag: str) -> str:
            return command[command.index(flag) + 1]

        assert value("--output-format") == "stream-json"
        assert "--verbose" in command
        assert value("--model") == "claude-test"
        assert value("--effort") == "high"
        assert value("--max-turns") == str(task.max_turns)
        # every built-in tool is removed; only the task's MCP tools are allowed
        assert value("--tools") == ""
        assert value("--allowedTools").split(",") == [
            f"mcp__frontiercad__{tool}" for tool in task.tool_allowlist
        ]
        assert value("--permission-mode") == "dontAsk"
        # no user/project/local settings, no other MCP servers, nothing persisted
        assert value("--setting-sources") == ""
        assert "--strict-mcp-config" in command
        assert "--no-session-persistence" in command
        assert json.loads(value("--mcp-config")) == {
            "mcpServers": {"frontiercad": {"type": "http", "url": "http://127.0.0.1:8765/mcp"}}
        }

    def test_effort_is_optional_and_max_turns_comes_from_config(self, task: Task) -> None:
        command = self.harness(max_turns=3).command(task)
        assert "--effort" not in command
        assert command[command.index("--max-turns") + 1] == "3"
        assert "at most 3 turns" in command[2]

    def test_missing_token_is_fatal_before_anything_runs(
        self, task: Task, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(TOKEN_ENV, raising=False)
        sandbox = FakeSandbox(tmp_path)
        with pytest.raises(FatalHarnessError, match=TOKEN_ENV):
            self.harness().run(task, sandbox)
        assert sandbox.exec_calls == []

    def test_run_passes_the_token_only_to_the_agent_process(
        self, task: Task, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(TOKEN_ENV, FAKE_TOKEN)
        sandbox = FakeSandbox(tmp_path, ExecResult(exit_code=0, stdout=SUCCESS_STREAM, stderr=""))
        trajectory = self.harness().run(task, sandbox)

        (call,) = sandbox.exec_calls
        assert call.user is ExecUser.AGENT
        assert call.workdir == AGENT_WORKDIR
        assert call.env[TOKEN_ENV] == FAKE_TOKEN
        assert FAKE_TOKEN not in " ".join(call.command)
        assert sandbox.copied_in == []  # the token is never written to a file in the sandbox

        assert trajectory.stop_reason is StopReason.COMPLETED
        assert trajectory.metadata["exit_code"] == 0
        assert trajectory.metadata["output_token_budget_exceeded"] is False
        dumped = trajectory.model_dump_json()
        assert FAKE_TOKEN not in dumped
        assert TOKEN_ENV not in dumped

    def test_the_raw_stream_is_kept_when_asked_for(
        self, task: Task, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(TOKEN_ENV, "oauth-secret")
        monkeypatch.setenv("FRONTIERCAD_KEEP_STREAM", str(tmp_path / "streams"))
        sandbox = FakeSandbox(tmp_path, ExecResult(exit_code=0, stdout=SUCCESS_STREAM, stderr=""))
        self.harness().run(task, sandbox)
        assert (tmp_path / "streams" / f"{task.id}.stream.jsonl").read_text() == SUCCESS_STREAM

    def test_run_raises_on_authentication_failure(
        self, task: Task, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(TOKEN_ENV, FAKE_TOKEN)
        sandbox = FakeSandbox(
            tmp_path, ExecResult(exit_code=1, stdout=AUTH_FAILURE_STREAM, stderr="")
        )
        with pytest.raises(FatalHarnessError):
            self.harness().run(task, sandbox)

    def test_timeout_and_budget_overrun_are_recorded(
        self, task: Task, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(TOKEN_ENV, FAKE_TOKEN)
        stream = "\n".join(
            [INIT, assistant("m1", [{"type": "text", "text": "hi"}], task.max_output_tokens + 1)]
        )
        sandbox = FakeSandbox(
            tmp_path, ExecResult(exit_code=137, stdout=stream, stderr="", timed_out=True)
        )
        trajectory = self.harness().run(task, sandbox)
        assert trajectory.stop_reason is StopReason.TIMEOUT
        assert trajectory.metadata["output_token_budget_exceeded"] is True


# ------------------------------------------------------------------------- sandbox tools


class TestSandboxToolClient:
    def test_list_and_call(self, task: Task, sample_source: TaskSource, tmp_path: Path) -> None:
        client = SandboxToolClient(started_sandbox(tmp_path, task, sample_source))
        specs = client.list_tools()
        assert all(isinstance(spec, ToolSpec) for spec in specs)
        assert {spec.name for spec in specs} == set(task.tool_allowlist)
        listed = client.call("list_files", {})
        assert isinstance(listed, ToolCallResult)
        assert "mating_part.step" in listed.text
        assert not listed.is_error

    def test_failures_become_error_results(self, task: Task, tmp_path: Path) -> None:
        timed_out = SandboxToolClient(
            FakeSandbox(tmp_path, ExecResult(exit_code=137, stdout="", stderr="", timed_out=True))
        ).call("measure", {})
        assert timed_out.is_error
        assert "timed out" in timed_out.text
        crashed = SandboxToolClient(
            FakeSandbox(tmp_path, ExecResult(exit_code=1, stdout="", stderr="trace"))
        ).call("measure", {})
        assert crashed.is_error
        garbled = SandboxToolClient(
            FakeSandbox(tmp_path, ExecResult(exit_code=0, stdout="not json", stderr=""))
        ).call("measure", {})
        assert garbled.is_error

    def test_result_accessors(self) -> None:
        result = ToolCallResult(
            is_error=False,
            content=(
                ContentBlock(type="text", text="a"),
                ContentBlock(type="image", mime_type="image/png", data="AAAA"),
                ContentBlock(type="text", text="b"),
            ),
        )
        assert result.text == "a\nb"
        assert len(result.images) == 1


# ---------------------------------------------------------------------------- ApiHarness


def call(name: str, arguments: dict[str, Any] | str, call_id: str = "c") -> ChatToolCall:
    payload = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return ChatToolCall(id=call_id, name=name, arguments_json=payload)


Turn = tuple[str, tuple[ChatToolCall, ...]]
ScriptEntry = Turn | str | BaseException | Callable[[ChatRequest], Turn]


class ScriptedClient(ChatClient):
    """Replays a list of assistant turns; a callable turn can react to the conversation."""

    def __init__(self, turns: Sequence[ScriptEntry], output_tokens: int = 100) -> None:
        self._turns = list(turns)
        self._output_tokens = output_tokens
        self.requests: list[ChatRequest] = []

    def secret_env_names(self) -> tuple[str, ...]:
        return ("SCRIPTED_API_KEY",)

    def complete(self, request: ChatRequest) -> ChatResponse:
        self.requests.append(request)
        entry = self._turns.pop(0)
        if isinstance(entry, BaseException):
            raise entry
        turn: Turn
        if isinstance(entry, str):
            turn = (entry, ())
        elif callable(entry):
            turn = entry(request)
        else:
            turn = entry
        text, calls = turn
        message: dict[str, Any] = {"role": "assistant", "content": text}
        if calls:
            message["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments_json},
                }
                for c in calls
            ]
        return ChatResponse(
            message=message,
            text=text,
            tool_calls=calls,
            usage=TokenUsage(input_tokens=1000, output_tokens=self._output_tokens),
        )


def last_tool_json(request: ChatRequest) -> dict[str, Any]:
    tool_messages = [m for m in request.messages if m["role"] == "tool"]
    parsed: dict[str, Any] = json.loads(tool_messages[-1]["content"])
    return parsed


class TestApiHarness:
    def harness(self, client: ChatClient, **overrides: Any) -> ApiHarness:
        return ApiHarness(ApiHarnessConfig(model="test/model", effort="low", **overrides), client)

    def test_identity(self) -> None:
        harness = self.harness(ScriptedClient([]))
        assert harness.name == "api"
        assert harness.egress_allowlist() == ()
        assert harness.secret_env_names() == ("SCRIPTED_API_KEY",)
        assert (
            ApiHarness(ApiHarnessConfig(model="m")).secret_env_names()
            == LiteLLMClient.SECRET_ENV_NAMES
        )

    def test_solves_the_sample_task_end_to_end(
        self, task: Task, sample_source: TaskSource, tmp_path: Path
    ) -> None:
        reference = (SAMPLES_DIR / SAMPLE_TASK_ID / "hidden" / "reference.py").read_text()

        def check_and_export(request: ChatRequest) -> Turn:
            handle = last_tool_json(request)["handle"]
            return (
                "Checking and exporting.",
                (
                    call("render", {"handle": handle, "views": ["iso"]}, "c3"),
                    call("export_step", {"handle": handle, "filename": "result.step"}, "c4"),
                ),
            )

        client = ScriptedClient(
            [
                ("Looking at the inputs.", (call("list_files", {}, "c1"),)),
                ("Modelling.", (call("run_code", {"code": reference}, "c2"),)),
                check_and_export,
                "Exported result.step.",
            ]
        )
        harness = self.harness(client)
        harness.reseed(1234)
        sandbox = started_sandbox(tmp_path, task, sample_source)
        trajectory = harness.run(task, sandbox)

        assert trajectory.stop_reason is StopReason.COMPLETED
        assert trajectory.turns == 4
        assert trajectory.usage.output_tokens == 400
        assert [s.role for s in trajectory.steps] == [
            "system", "user",
            "assistant", "tool", "user",
            "assistant", "tool", "user",
            "assistant", "tool", "tool", "user",
            "assistant",
        ]  # fmt: skip
        render_step = trajectory.steps[9]
        assert render_step.image_count == 1
        assert "aW1hZ2U=" not in trajectory.model_dump_json()

        # The request carries the model settings, the seed and the task's tools.
        first = client.requests[0]
        assert (first.model, first.effort, first.seed) == ("test/model", "low", 1234)
        assert {t["function"]["name"] for t in first.tools} == set(task.tool_allowlist)
        # Images come back to the model in the user message that follows the tool results.
        image_message = client.requests[3].messages[-1]
        assert image_message["role"] == "user"
        assert [part["type"] for part in image_message["content"]] == ["text", "image_url"]

        # The deliverable the agent exported really passes the grader.
        with sample_source.hidden(task.id) as hidden:
            report = Grader().grade(
                sample_source.grader_config(task.id),
                sandbox.workspace / "out" / "result.step",
                hidden,
            )
        assert report.score == 1.0

    def test_limits_and_usage_are_stated_every_round(
        self, task: Task, sample_source: TaskSource, tmp_path: Path
    ) -> None:
        client = ScriptedClient(
            [("", (call("list_files", {}),)), ("", (call("list_files", {}),)), "done"],
            output_tokens=250,
        )
        self.harness(client).run(task, started_sandbox(tmp_path, task, sample_source))
        budget = task.max_output_tokens
        for round_index, request in enumerate(client.requests):
            system = request.messages[0]["content"]
            assert f"at most {task.max_turns} turns" in system
            assert f"{budget} output tokens" in system
            last = request.messages[-1]
            assert last["role"] == "user"
            expected = (
                f"[budget] turns used: {round_index} of {task.max_turns}. "
                f"Output tokens used: {round_index * 250} of {budget}."
            )
            assert expected in last["content"]

    def test_turn_limit_is_enforced(
        self, task: Task, sample_source: TaskSource, tmp_path: Path
    ) -> None:
        client = ScriptedClient([("", (call("list_files", {}),)) for _ in range(10)])
        trajectory = self.harness(client, max_turns=3).run(
            task, started_sandbox(tmp_path, task, sample_source)
        )
        assert trajectory.stop_reason is StopReason.MAX_TURNS
        assert trajectory.turns == 3
        assert len(client.requests) == 3

    def test_output_token_budget_is_enforced(
        self, task: Task, sample_source: TaskSource, tmp_path: Path
    ) -> None:
        per_turn = task.max_output_tokens // 2 - 1000
        client = ScriptedClient(
            [("", (call("list_files", {}),)) for _ in range(10)], output_tokens=per_turn
        )
        trajectory = self.harness(client, max_tokens_per_turn=20_000).run(
            task, started_sandbox(tmp_path, task, sample_source)
        )
        assert trajectory.stop_reason is StopReason.TOKEN_BUDGET
        assert trajectory.turns == 3
        # Each request may spend at most what is left of the budget.
        assert [r.max_tokens for r in client.requests] == [
            20_000,
            task.max_output_tokens - per_turn,
            task.max_output_tokens - 2 * per_turn,
        ]
        assert trajectory.usage.output_tokens >= task.max_output_tokens

    def test_bad_tool_calls_are_answered_with_errors(
        self, task: Task, sample_source: TaskSource, tmp_path: Path
    ) -> None:
        client = ScriptedClient(
            [
                (
                    "",
                    (
                        call("shell", {"cmd": "ls"}, "c1"),
                        call("measure", "{not json", "c2"),
                        call("measure", {"handle": "s-unknown"}, "c3"),
                    ),
                ),
                "giving up",
            ]
        )
        trajectory = self.harness(client).run(task, started_sandbox(tmp_path, task, sample_source))
        tool_steps = [s for s in trajectory.steps if s.role == "tool"]
        assert [s.is_error for s in tool_steps] == [True, True, True]
        assert "not available" in tool_steps[0].text
        assert "not a JSON object" in tool_steps[1].text
        assert "unknown handle" in tool_steps[2].text
        assert trajectory.stop_reason is StopReason.COMPLETED

    def test_tools_outside_the_allowlist_are_not_offered(
        self, task: Task, sample_source: TaskSource, tmp_path: Path
    ) -> None:
        restricted = task.model_copy(update={"tool_allowlist": ("run_code", "export_step")})
        client = ScriptedClient(["done"])
        self.harness(client).run(restricted, started_sandbox(tmp_path, restricted, sample_source))
        assert [t["function"]["name"] for t in client.requests[0].tools] == [
            "run_code",
            "export_step",
        ]

    def test_api_failure_is_fatal(
        self, task: Task, sample_source: TaskSource, tmp_path: Path
    ) -> None:
        client = ScriptedClient([FatalHarnessError("usage limit reached")])
        with pytest.raises(FatalHarnessError, match="usage limit"):
            self.harness(client).run(task, started_sandbox(tmp_path, task, sample_source))


class TestLiteLLMClient:
    def request(self) -> ChatRequest:
        return ChatRequest(
            model="anthropic/claude-test",
            messages=({"role": "user", "content": "hi"},),
            tools=(),
            max_tokens=100,
            seed=7,
            effort="low",
        )

    def test_parses_text_tool_calls_and_usage(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: dict[str, Any] = {}
        real_completion = litellm.completion

        def fake_completion(**kwargs: Any) -> Any:
            seen.update(kwargs)
            return real_completion(
                model=kwargs["model"],
                messages=kwargs["messages"],
                mock_response="hello there",
                mock_tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "measure", "arguments": '{"handle": "h"}'},
                    }
                ],
            )

        monkeypatch.setattr(litellm, "completion", fake_completion)
        response = LiteLLMClient().complete(self.request())
        assert response.text == "hello there"
        assert response.tool_calls == (
            ChatToolCall(id="call_1", name="measure", arguments_json='{"handle": "h"}'),
        )
        assert response.message["role"] == "assistant"
        assert response.usage.output_tokens > 0
        assert (seen["seed"], seen["max_tokens"], seen["reasoning_effort"]) == (7, 100, "low")

    def test_api_errors_are_fatal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def failing(**kwargs: Any) -> Any:
            raise AuthenticationError("bad key", llm_provider="anthropic", model="m")

        monkeypatch.setattr(litellm, "completion", failing)
        with pytest.raises(FatalHarnessError, match="AuthenticationError"):
            LiteLLMClient().complete(self.request())
