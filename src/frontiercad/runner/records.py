"""What a run leaves on disk.

::

    <run-dir>/
        rollouts.jsonl                      one RolloutRecord per finished rollout
        deliverables/
            manifest.json                   RunManifest: what produced these files
            <task-id>/attempt_<k>.step      the deliverable of attempt k (1-based)

The ``deliverables/`` directory is exactly what ``frontiercad score`` consumes.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from frontiercad.harness.base import TokenUsage, Trajectory

MANIFEST_NAME = "manifest.json"
RECORDS_NAME = "rollouts.jsonl"
DELIVERABLES_DIR = "deliverables"
REDACTED = "[REDACTED]"
MIN_SECRET_LENGTH = 8


class RunStoreError(Exception):
    """A run directory is unreadable or belongs to a different run configuration."""


def deliverable_path(deliverables_dir: Path, task_id: str, attempt: int) -> Path:
    """Where the deliverable of ``attempt`` (1-based) of ``task_id`` lives."""
    return deliverables_dir / task_id / f"attempt_{attempt}.step"


def program_path(deliverables_dir: Path, task_id: str, attempt: int) -> Path:
    """Where the program handed in with ``submit_program`` lives, for a task whose
    answer is a program."""
    return deliverables_dir / task_id / f"attempt_{attempt}.py"


class Limits(BaseModel):
    """The turn limit and output-token budget a run was held to."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_turns: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)


class RunManifest(BaseModel):
    """Identifies the configuration that produced a set of deliverables."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    benchmark_version: str
    bundle_name: str
    bundle_checksum: str
    harness: str
    model: str
    effort: str | None
    attempts: int = Field(gt=0)
    seed: int
    limits: Limits


class Timings(BaseModel):
    model_config = ConfigDict(frozen=True)

    started_at: str
    sandbox_start_s: float
    agent_s: float
    total_s: float


class RolloutRecord(BaseModel):
    """One line of ``rollouts.jsonl``."""

    model_config = ConfigDict(frozen=True)

    task_id: str
    attempt: int = Field(gt=0)
    harness: str
    model: str
    effort: str | None
    seed: int
    trajectory: Trajectory
    timings: Timings
    tokens: TokenUsage
    deliverable: str | None


class Redactor:
    """Replaces known secret values with a placeholder before anything is written."""

    def __init__(self, secrets: Iterable[str]) -> None:
        # Longest first, so a secret that contains another is replaced whole.
        self._secrets = sorted(
            {s for s in secrets if len(s) >= MIN_SECRET_LENGTH}, key=len, reverse=True
        )

    @classmethod
    def from_environment(cls, names: Iterable[str], environ: Mapping[str, str]) -> Redactor:
        return cls(environ[name] for name in names if environ.get(name))

    def scrub(self, text: str) -> str:
        for secret in self._secrets:
            text = text.replace(secret, REDACTED)
        return text


class RunStore:
    """Reads and appends the records of one run directory."""

    def __init__(self, directory: Path, redactor: Redactor | None = None) -> None:
        self._directory = directory
        self._redactor = redactor if redactor is not None else Redactor(())

    @property
    def directory(self) -> Path:
        return self._directory

    @property
    def deliverables_dir(self) -> Path:
        return self._directory / DELIVERABLES_DIR

    @property
    def records_path(self) -> Path:
        return self._directory / RECORDS_NAME

    def open(self, manifest: RunManifest) -> None:
        """Create the run directory, or check that an existing one matches ``manifest``."""
        manifest_path = self.deliverables_dir / MANIFEST_NAME
        if manifest_path.is_file():
            try:
                existing = RunManifest.model_validate_json(manifest_path.read_bytes())
            except ValidationError as exc:
                raise RunStoreError(f"unreadable run manifest {manifest_path}: {exc}") from exc
            if existing != manifest:
                raise RunStoreError(
                    f"{self._directory} holds a run with a different configuration; "
                    "use another --out directory or the same settings to resume"
                )
            return
        self.deliverables_dir.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")

    def records(self) -> list[RolloutRecord]:
        if not self.records_path.is_file():
            return []
        records: list[RolloutRecord] = []
        with self.records_path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    records.append(RolloutRecord.model_validate_json(line))
                except ValidationError as exc:
                    raise RunStoreError(
                        f"{self.records_path}:{number} is not a valid rollout record: {exc}"
                    ) from exc
        return records

    def completed(self) -> set[tuple[str, int]]:
        """The ``(task_id, attempt)`` pairs already recorded."""
        return {(record.task_id, record.attempt) for record in self.records()}

    def append(self, record: RolloutRecord) -> None:
        """Durably append one record, with secrets scrubbed."""
        line = self._redactor.scrub(record.model_dump_json())
        with self.records_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
