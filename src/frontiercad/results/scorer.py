"""Scoring: turn a folder of deliverables into a result file."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from frontiercad import BENCHMARK_VERSION
from frontiercad.results.grading import GradingBackend
from frontiercad.results.schema import (
    AttemptResult,
    AttemptStatus,
    ResultFile,
    TaskResult,
    pass_at_1,
    pass_at_n,
)
from frontiercad.runner.records import Limits, deliverable_path
from frontiercad.tasks.sources import TaskSource
from frontiercad.verifiers.digest import scorer_digest

Reporter = Callable[[str], None]


class ScoringError(Exception):
    """The deliverables folder does not fit the task source."""


class RunInfo(BaseModel):
    """What produced the deliverables being scored."""

    model_config = ConfigDict(frozen=True)

    model: str = Field(min_length=1)
    harness: str = Field(min_length=1)
    effort: str | None = None
    attempts: int = Field(gt=0)
    limits: Limits


class Scorer:
    """Scores deliverables laid out as ``<dir>/<task-id>/attempt_<k>.step``.

    Scoring knows nothing about how the deliverables were made, so it works for any
    harness. An attempt without a file is a failed attempt.
    """

    def __init__(
        self, source: TaskSource, backend: GradingBackend, report: Reporter | None = None
    ) -> None:
        self._source = source
        self._backend = backend
        self._report: Reporter = report if report is not None else lambda _line: None

    @staticmethod
    def discover_attempts(deliverables_dir: Path) -> int:
        """The highest attempt number present in a deliverables folder (at least 1)."""
        numbers = [
            int(path.stem.removeprefix("attempt_"))
            for path in deliverables_dir.glob("*/attempt_*.step")
            if path.stem.removeprefix("attempt_").isdigit()
        ]
        return max(numbers, default=1)

    def default_limits(self) -> Limits:
        """The limits the source's tasks declare (the largest, if they differ)."""
        tasks = self._source.tasks()
        if not tasks:
            raise ScoringError("the task source holds no tasks")
        return Limits(
            max_turns=max(t.max_turns for t in tasks),
            max_output_tokens=max(t.max_output_tokens for t in tasks),
        )

    def score(self, deliverables_dir: Path, info: RunInfo) -> ResultFile:
        if not deliverables_dir.is_dir():
            raise ScoringError(f"deliverables folder not found: {deliverables_dir}")
        task_ids = self._source.task_ids()
        unknown = sorted(
            p.name for p in deliverables_dir.iterdir() if p.is_dir() and p.name not in task_ids
        )
        if unknown:
            raise ScoringError(f"deliverables for tasks that are not in the source: {unknown}")

        tasks: list[TaskResult] = []
        for task_id in task_ids:
            config = self._source.grader_config(task_id)
            attempts: list[AttemptResult] = []
            for attempt in range(1, info.attempts + 1):
                candidate = deliverable_path(deliverables_dir, task_id, attempt)
                if not candidate.is_file():
                    result = AttemptResult(
                        attempt=attempt,
                        status=AttemptStatus.MISSING_DELIVERABLE,
                        score=0.0,
                        checks=(),
                    )
                else:
                    with self._source.hidden(task_id) as hidden_dir:
                        graded = self._backend.grade(config, candidate, hidden_dir)
                    result = AttemptResult(
                        attempt=attempt,
                        status=AttemptStatus.SCORED
                        if graded.score is not None
                        else AttemptStatus.VERIFIER_ERROR,
                        score=graded.score,
                        checks=graded.results,
                        verifier_errors=graded.verifier_errors,
                    )
                self._report(f"{task_id} attempt {attempt}: {result.status.value}, {result.score}")
                attempts.append(result)
            task = self._source.load_task(task_id)
            tasks.append(
                TaskResult(
                    task_id=task_id,
                    tags=task.tags,
                    dataset=task.dataset.name if task.dataset else None,
                    attempts=tuple(attempts),
                )
            )

        return ResultFile(
            benchmark_version=BENCHMARK_VERSION,
            bundle_name=self._source.name,
            bundle_checksum=self._source.checksum,
            scorer_digest=scorer_digest(),
            model=info.model,
            harness=info.harness,
            effort=info.effort,
            limits=info.limits,
            attempts_per_task=info.attempts,
            tasks=tuple(tasks),
            pass_at_1=pass_at_1(tasks),
            pass_at_n=pass_at_n(tasks),
        )
