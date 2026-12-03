"""Runs rollouts strictly one at a time."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict

from frontiercad.harness.base import AgentHarness, FatalHarnessError
from frontiercad.runner.records import (
    RolloutRecord,
    RunStore,
    Timings,
    deliverable_path,
    program_path,
)
from frontiercad.sandbox.base import DELIVERABLE_PATH, PROGRAM_PATH, WORKSPACE, SandboxBackend
from frontiercad.tasks.models import Task
from frontiercad.tasks.sources import TaskSource

Reporter = Callable[[str], None]


def derive_seed(base_seed: int, task_id: str, attempt: int) -> int:
    """The seed of one rollout: a fixed function of the run seed, task and attempt."""
    digest = hashlib.sha256(f"{base_seed}:{task_id}:{attempt}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


class RunSummary(BaseModel):
    """What a call to :meth:`Runner.run` did."""

    model_config = ConfigDict(frozen=True)

    completed: int
    skipped: int
    stopped_early: str | None = None

    @property
    def finished(self) -> bool:
        return self.stopped_early is None


class Runner:
    """Runs ``attempts`` rollouts of every task in a source, sequentially.

    Each rollout gets a fresh sandbox that is destroyed afterwards. A rollout is
    recorded only once it has finished, so a run that is interrupted, or stopped by
    a usage limit or authentication failure, resumes at the first unrecorded
    ``(task, attempt)`` when started again.
    """

    def __init__(
        self,
        source: TaskSource,
        harness: AgentHarness,
        sandbox: SandboxBackend,
        store: RunStore,
        attempts: int,
        seed: int = 0,
        report: Reporter | None = None,
    ) -> None:
        if attempts < 1:
            raise ValueError("attempts must be at least 1")
        self._source = source
        self._harness = harness
        self._sandbox = sandbox
        self._store = store
        self._attempts = attempts
        self._seed = seed
        self._report: Reporter = report if report is not None else lambda _line: None

    def run(self) -> RunSummary:
        done = self._store.completed()
        completed = skipped = 0
        for task in self._source.tasks():
            for attempt in range(1, self._attempts + 1):
                if (task.id, attempt) in done:
                    skipped += 1
                    self._report(f"{task.id} attempt {attempt}: already recorded, skipping")
                    continue
                try:
                    record = self._rollout(task, attempt)
                except FatalHarnessError as exc:
                    self._report(f"{task.id} attempt {attempt}: stopping the run: {exc}")
                    return RunSummary(completed=completed, skipped=skipped, stopped_early=str(exc))
                self._store.append(record)
                completed += 1
                over = record.tokens.output_tokens > task.max_output_tokens
                self._report(
                    f"{task.id} attempt {attempt}: {record.trajectory.stop_reason.value}, "
                    f"{record.trajectory.turns} turns, "
                    f"{record.tokens.output_tokens} output tokens"
                    f"{f' (over the budget of {task.max_output_tokens})' if over else ''}, "
                    f"deliverable {'saved' if record.deliverable else 'missing'}"
                )
        return RunSummary(completed=completed, skipped=skipped)

    def _rollout(self, task: Task, attempt: int) -> RolloutRecord:
        seed = derive_seed(self._seed, task.id, attempt)
        started_at = datetime.now(UTC).isoformat(timespec="seconds")
        begin = time.monotonic()
        # A task whose answer is a program hands in a Python file, not a STEP file.
        is_program = "submit_program" in task.tool_allowlist
        where = program_path if is_program else deliverable_path
        target = where(self._store.deliverables_dir, task.id, attempt)
        target.unlink(missing_ok=True)
        try:
            self._sandbox.start(task)
            # Only the task's input files go in. The hidden directory is never touched here.
            with self._source.inputs(task.id) as inputs_dir:
                self._sandbox.copy_in(inputs_dir, WORKSPACE)
            ready = time.monotonic()
            self._harness.reseed(seed)
            trajectory = self._harness.run(task, self._sandbox)
            finished = time.monotonic()
            try:
                self._sandbox.copy_out(PROGRAM_PATH if is_program else DELIVERABLE_PATH, target)
                deliverable: str | None = target.relative_to(self._store.directory).as_posix()
            except FileNotFoundError:
                deliverable = None
        finally:
            self._sandbox.stop()
        return RolloutRecord(
            task_id=task.id,
            attempt=attempt,
            harness=self._harness.name,
            model=self._harness.config.model,
            effort=self._harness.config.effort,
            seed=seed,
            trajectory=trajectory,
            timings=Timings(
                started_at=started_at,
                sandbox_start_s=round(ready - begin, 3),
                agent_s=round(finished - ready, 3),
                total_s=round(time.monotonic() - begin, 3),
            ),
            tokens=trajectory.usage,
            deliverable=deliverable,
        )
