"""The result file: the published record of how a model scored."""

from __future__ import annotations

import math
from collections.abc import Sequence
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from frontiercad.runner.records import Limits
from frontiercad.verifiers.base import CheckResult

SCHEMA_VERSION = 1


class AttemptStatus(StrEnum):
    SCORED = "scored"
    """The deliverable was graded; ``score`` is 0.0 or 1.0."""
    MISSING_DELIVERABLE = "missing_deliverable"
    """No STEP file was handed in. Counts as a failed attempt with score 0.0."""
    VERIFIER_ERROR = "verifier_error"
    """A hard-gate verifier raised. Not an attempt outcome: ``score`` is null and
    the attempt is left out of pass@k."""


class AttemptResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    attempt: int = Field(gt=0)
    status: AttemptStatus
    score: float | None
    checks: tuple[CheckResult, ...]
    verifier_errors: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> AttemptResult:
        if self.status is AttemptStatus.VERIFIER_ERROR:
            if self.score is not None:
                raise ValueError("a verifier_error attempt has no score")
        elif self.score not in (0.0, 1.0):
            raise ValueError("score must be 0.0 or 1.0")
        elif self.status is AttemptStatus.MISSING_DELIVERABLE and self.score != 0.0:
            raise ValueError("a missing deliverable scores 0.0")
        return self


class TaskResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str
    # The task's tags (for example "experimental"), copied here so that a result file
    # can be split by tag without the task set.
    tags: tuple[str, ...] = ()
    # Name of the published dataset the task was built from, if any.
    dataset: str | None = None
    attempts: tuple[AttemptResult, ...]

    def counted_scores(self) -> list[float]:
        """Scores of the attempts that count towards pass@k."""
        return [a.score for a in self.attempts if a.score is not None]


def pass_at_1(tasks: Sequence[TaskResult]) -> float:
    """Expected pass rate of a single attempt: the mean over tasks of the fraction
    of that task's counted attempts that passed."""
    rates = [sum(s) / len(s) for s in (t.counted_scores() for t in tasks) if s]
    return sum(rates) / len(rates) if rates else 0.0


def pass_at_n(tasks: Sequence[TaskResult]) -> float:
    """Fraction of tasks with at least one passing attempt among the counted ones."""
    best = [max(s) for s in (t.counted_scores() for t in tasks) if s]
    return sum(best) / len(best) if best else 0.0


class ResultFile(BaseModel):
    """A complete, self-describing scoring result."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = SCHEMA_VERSION
    benchmark_version: str
    bundle_name: str
    bundle_checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    scorer_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    model: str = Field(min_length=1)
    harness: str = Field(min_length=1)
    effort: str | None
    limits: Limits
    attempts_per_task: int = Field(gt=0)
    tasks: tuple[TaskResult, ...] = Field(min_length=1)
    pass_at_1: float = Field(ge=0.0, le=1.0)
    pass_at_n: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _consistent(self) -> ResultFile:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {self.schema_version}")
        ids = [t.task_id for t in self.tasks]
        if len(set(ids)) != len(ids):
            raise ValueError("task ids must be unique")
        expected = list(range(1, self.attempts_per_task + 1))
        for task in self.tasks:
            if [a.attempt for a in task.attempts] != expected:
                raise ValueError(
                    f"task {task.task_id!r} must list attempts 1..{self.attempts_per_task} in order"
                )
        if not math.isclose(self.pass_at_1, pass_at_1(self.tasks), abs_tol=1e-9):
            raise ValueError("pass_at_1 does not match the per-attempt scores")
        if not math.isclose(self.pass_at_n, pass_at_n(self.tasks), abs_tol=1e-9):
            raise ValueError("pass_at_n does not match the per-attempt scores")
        return self

    def verifier_error_count(self) -> int:
        return sum(
            1 for t in self.tasks for a in t.attempts if a.status is AttemptStatus.VERIFIER_ERROR
        )
