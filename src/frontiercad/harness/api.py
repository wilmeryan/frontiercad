"""ApiHarness: the standard harness, a tool-calling loop over an LLM API via LiteLLM."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, ValidationError

from frontiercad.harness.base import (
    AgentHarness,
    FatalHarnessError,
    HarnessConfig,
    StopReason,
    TokenUsage,
    ToolCall,
    Trajectory,
    TrajectoryStep,
)
from frontiercad.harness.prompt import StandardPrompt
from frontiercad.harness.sandbox_tools import SandboxToolClient, ToolCallResult, ToolSpec
from frontiercad.sandbox.base import SandboxBackend, SandboxTimeoutError
from frontiercad.tasks.models import Task

Message = dict[str, Any]

_ARGUMENTS: TypeAdapter[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue])


class ChatToolCall(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    arguments_json: str


class ChatRequest(BaseModel):
    """One request to the model, in OpenAI chat-completions shape."""

    model_config = ConfigDict(frozen=True)

    model: str
    messages: tuple[Message, ...]
    tools: tuple[Message, ...]
    max_tokens: int
    seed: int
    effort: str | None = None


class ChatResponse(BaseModel):
    """The model's reply. ``message`` is the assistant message to append verbatim."""

    model_config = ConfigDict(frozen=True)

    message: Message
    text: str
    tool_calls: tuple[ChatToolCall, ...]
    usage: TokenUsage


class ChatClient(ABC):
    """An LLM API that can answer a chat request with text and tool calls."""

    @abstractmethod
    def complete(self, request: ChatRequest) -> ChatResponse:
        """Get the next assistant message. Raise :class:`FatalHarnessError` if the API
        fails (authentication, usage limit, or errors that survive retries)."""

    @abstractmethod
    def secret_env_names(self) -> tuple[str, ...]:
        """Environment variables this client may read credentials from."""


class LiteLLMClient(ChatClient):
    """Calls any provider LiteLLM supports. Credentials come from the provider's
    usual environment variables (for example ``ANTHROPIC_API_KEY``)."""

    SECRET_ENV_NAMES: tuple[str, ...] = (
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "MISTRAL_API_KEY",
        "XAI_API_KEY",
        "DEEPSEEK_API_KEY",
        "OPENROUTER_API_KEY",
        "TOGETHERAI_API_KEY",
        "AZURE_API_KEY",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
    )

    def __init__(self, retries: int = 3) -> None:
        self._retries = retries

    def secret_env_names(self) -> tuple[str, ...]:
        return self.SECRET_ENV_NAMES

    def complete(self, request: ChatRequest) -> ChatResponse:
        import litellm

        optional: dict[str, Any] = {}
        if request.effort is not None:
            optional["reasoning_effort"] = request.effort
        try:
            # Not streaming, so this is a ModelResponse; litellm types it as a union with
            # its streaming and async forms.
            response: Any = litellm.completion(
                model=request.model,
                messages=list(request.messages),
                tools=list(request.tools),
                max_tokens=request.max_tokens,
                seed=request.seed,
                num_retries=self._retries,
                drop_params=True,
                **optional,
            )
        except Exception as exc:
            # Authentication failures, usage limits and API errors that outlive the
            # retries all stop the run; none of them is the model's doing.
            raise FatalHarnessError(f"model API failure: {type(exc).__name__}: {exc}") from exc
        try:
            message = response.choices[0].message
            usage = response.usage
            calls = tuple(
                ChatToolCall(
                    id=call.id or f"call_{index}",
                    name=call.function.name or "",
                    arguments_json=call.function.arguments or "{}",
                )
                for index, call in enumerate(message.tool_calls or [])
            )
            details = getattr(usage, "prompt_tokens_details", None)
            return ChatResponse(
                message=message.model_dump(exclude_none=True),
                text=message.content or "",
                tool_calls=calls,
                usage=TokenUsage(
                    input_tokens=usage.prompt_tokens or 0,
                    output_tokens=usage.completion_tokens or 0,
                    cache_read_input_tokens=getattr(details, "cached_tokens", None) or 0,
                    cache_creation_input_tokens=getattr(usage, "cache_creation_input_tokens", None)
                    or 0,
                ),
            )
        except (AttributeError, IndexError, TypeError) as exc:
            raise FatalHarnessError(f"model API returned an unreadable response: {exc}") from exc


class ApiHarnessConfig(HarnessConfig):
    """Settings of the standard harness."""

    max_tokens_per_turn: int = Field(default=8192, gt=0)


class ApiHarness(AgentHarness):
    """The standard harness.

    The model runs outside the sandbox and reaches the sandbox's tools through the
    backend, so the sandbox needs no network and never holds a credential. The
    task's turn limit and output-token budget are enforced here, and every round
    tells the model both limits and how much of each it has used.
    """

    def __init__(self, config: ApiHarnessConfig, client: ChatClient | None = None) -> None:
        super().__init__(config)
        self._api_config = config
        self._client = client if client is not None else LiteLLMClient()

    @property
    def name(self) -> str:
        return "api"

    def egress_allowlist(self) -> tuple[str, ...]:
        return ()

    def secret_env_names(self) -> tuple[str, ...]:
        return self._client.secret_env_names()

    def run(self, task: Task, sandbox: SandboxBackend) -> Trajectory:
        max_turns = self.turn_limit(task)
        tools = SandboxToolClient(sandbox)
        specs = [spec for spec in tools.list_tools() if spec.name in task.tool_allowlist]
        tool_schemas = tuple(self._tool_schema(spec) for spec in specs)

        system = StandardPrompt.instructions(task, max_turns)
        opening = (
            StandardPrompt.task_message(task)
            + "\n"
            + StandardPrompt.budget_line(task, max_turns, turns_used=0, tokens_used=0)
        )
        messages: list[Message] = [
            {"role": "system", "content": system},
            {"role": "user", "content": opening},
        ]
        steps = [
            TrajectoryStep(role="system", text=system),
            TrajectoryStep(role="user", text=opening),
        ]
        usage = TokenUsage()
        turns = 0
        error: str | None = None

        while True:
            if turns >= max_turns:
                stop_reason = StopReason.MAX_TURNS
                break
            remaining = task.max_output_tokens - usage.output_tokens
            if remaining <= 0:
                stop_reason = StopReason.TOKEN_BUDGET
                break
            response = self._client.complete(
                ChatRequest(
                    model=self.config.model,
                    messages=tuple(messages),
                    tools=tool_schemas,
                    max_tokens=min(remaining, self._api_config.max_tokens_per_turn),
                    seed=self.seed,
                    effort=self.config.effort,
                )
            )
            turns += 1
            usage = usage + response.usage
            messages.append(response.message)
            parsed_calls = [self._parse_call(call) for call in response.tool_calls]
            steps.append(
                TrajectoryStep(
                    role="assistant",
                    text=response.text,
                    tool_calls=tuple(call for call, _ in parsed_calls),
                )
            )
            if not response.tool_calls:
                stop_reason = StopReason.COMPLETED
                break

            images: list[Message] = []
            try:
                for call, problem in parsed_calls:
                    outcome = self._execute(tools, task, call, problem)
                    messages.append(
                        {"role": "tool", "tool_call_id": call.id, "content": outcome.text}
                    )
                    steps.append(
                        TrajectoryStep(
                            role="tool",
                            text=outcome.text,
                            tool_call_id=call.id,
                            is_error=outcome.is_error,
                            image_count=len(outcome.images),
                        )
                    )
                    images.extend(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{image.mime_type};base64,{image.data}"},
                        }
                        for image in outcome.images
                    )
            except SandboxTimeoutError as exc:
                stop_reason = StopReason.TIMEOUT
                error = str(exc)
                break

            # Each round ends by restating the limits and what has been used so far.
            budget = StandardPrompt.budget_line(task, max_turns, turns, usage.output_tokens)
            if images:
                budget_content: str | list[Message] = [
                    {"type": "text", "text": f"Images returned by the tools above.\n{budget}"},
                    *images,
                ]
            else:
                budget_content = budget
            messages.append({"role": "user", "content": budget_content})
            steps.append(TrajectoryStep(role="user", text=budget, image_count=len(images)))

        return Trajectory(
            steps=tuple(steps),
            usage=usage,
            turns=turns,
            stop_reason=stop_reason,
            error=error,
            metadata={"tools": [spec.name for spec in specs]},
        )

    @staticmethod
    def _tool_schema(spec: ToolSpec) -> Message:
        return {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.input_schema,
            },
        }

    @staticmethod
    def _parse_call(call: ChatToolCall) -> tuple[ToolCall, str | None]:
        """Decode a tool call's arguments. Returns the call and a problem, if any."""
        try:
            arguments = _ARGUMENTS.validate_python(json.loads(call.arguments_json or "{}"))
        except (json.JSONDecodeError, ValidationError) as exc:
            problem = f"arguments are not a JSON object: {exc}"
            return ToolCall(id=call.id, name=call.name, arguments={}), problem
        return ToolCall(id=call.id, name=call.name, arguments=arguments), None

    @staticmethod
    def _execute(
        tools: SandboxToolClient, task: Task, call: ToolCall, problem: str | None
    ) -> ToolCallResult:
        if problem is not None:
            return SandboxToolClient.failure(f"{call.name}: {problem}")
        if call.name not in task.tool_allowlist:
            return SandboxToolClient.failure(f"tool {call.name!r} is not available in this task")
        return tools.call(call.name, call.arguments)
