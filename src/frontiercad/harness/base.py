"""The harness extension point and the trajectory models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from frontiercad.sandbox.base import SandboxBackend
from frontiercad.tasks.models import Task


class FatalHarnessError(Exception):
    """The run cannot continue: a usage limit was hit or authentication failed.

    The runner stops cleanly when it sees this and does not record the rollout as
    an attempt, so the run can be resumed later.
    """


class TokenUsage(BaseModel):
    """Token counts for a rollout."""

    model_config = ConfigDict(frozen=True)

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_input_tokens=self.cache_read_input_tokens + other.cache_read_input_tokens,
            cache_creation_input_tokens=self.cache_creation_input_tokens
            + other.cache_creation_input_tokens,
        )


class ToolCall(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    arguments: dict[str, JsonValue]


class TrajectoryStep(BaseModel):
    """One message of a rollout. Image payloads are not stored, only counted."""

    model_config = ConfigDict(frozen=True)

    role: Literal["system", "user", "assistant", "tool"]
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    is_error: bool = False
    image_count: int = 0


class StopReason(StrEnum):
    COMPLETED = "completed"
    MAX_TURNS = "max_turns"
    TOKEN_BUDGET = "token_budget"  # noqa: S105 - a stop reason, not a secret
    TIMEOUT = "timeout"
    ERROR = "error"


class Trajectory(BaseModel):
    """Everything an agent said and did during one rollout.

    A trajectory holds messages, tool calls and counters only. It never holds
    environment variables or credentials.
    """

    model_config = ConfigDict(frozen=True)

    steps: tuple[TrajectoryStep, ...]
    usage: TokenUsage
    turns: int
    stop_reason: StopReason
    error: str | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])


class HarnessConfig(BaseModel):
    """Settings common to every harness.

    ``max_turns`` overrides the task's turn limit when set; by default the task's
    own limit applies.
    """

    model_config = ConfigDict(frozen=True)

    model: str = Field(min_length=1)
    effort: str | None = None
    max_turns: int | None = Field(default=None, gt=0)


class AgentHarness(ABC):
    """Drives one model through one task inside a started sandbox."""

    def __init__(self, config: HarnessConfig) -> None:
        self._config = config
        self._seed = 0

    @property
    def config(self) -> HarnessConfig:
        return self._config

    @property
    def seed(self) -> int:
        return self._seed

    def reseed(self, seed: int) -> None:
        """Set the seed for the next rollout."""
        self._seed = seed

    def turn_limit(self, task: Task) -> int:
        return self._config.max_turns if self._config.max_turns is not None else task.max_turns

    @property
    @abstractmethod
    def name(self) -> str:
        """Short harness name recorded in results (for example ``api``)."""

    @abstractmethod
    def egress_allowlist(self) -> tuple[str, ...]:
        """``host:port`` destinations the sandbox itself must reach; empty for none."""

    @abstractmethod
    def secret_env_names(self) -> tuple[str, ...]:
        """Names of the environment variables this harness reads credentials from."""

    @abstractmethod
    def run(self, task: Task, sandbox: SandboxBackend) -> Trajectory:
        """Run the agent on ``task``. Raise :class:`FatalHarnessError` on a usage
        limit or authentication failure."""
