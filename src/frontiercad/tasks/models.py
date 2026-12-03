"""Pydantic models for tasks, grader configs and bundle manifests."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, JsonValue, model_validator

from frontiercad.canary import require_canary

Canary = Annotated[str, AfterValidator(require_canary)]
Identifier = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]
FileName = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")]


# Well-known task tags. A tag marks a group of tasks so that results can be reported with
# or without it; it never changes how a task is run or graded.
TAG_EXPERIMENTAL = "experimental"  # not part of the headline score
TAG_REAL_ASSEMBLY = "real-assembly"  # built from a published CAD assembly, not generated


class Difficulty(StrEnum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class Dataset(BaseModel):
    """The published data a task was built from: where it is, which revision, and its
    licence (the attribution a licence asks for travels with the task this way).

    Metadata for people and result files. Like ``tags`` it is never shown to the agent,
    which gets the prompt and the input files only."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: Identifier
    url: Annotated[str, Field(pattern=r"^https://")]
    licence: Annotated[str, Field(min_length=1)]  # SPDX identifier where one exists
    revision: Annotated[str, Field(min_length=1)]  # commit, release or record version


class Task(BaseModel):
    """What the agent is given. Nothing here is secret."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canary: Canary
    id: Identifier
    family: Identifier
    difficulty: Difficulty
    tags: tuple[Identifier, ...] = ()
    dataset: Dataset | None = None
    prompt: Annotated[str, Field(min_length=1)]
    input_files: tuple[FileName, ...] = ()
    tool_allowlist: Annotated[tuple[Identifier, ...], Field(min_length=1)]
    max_turns: Annotated[int, Field(gt=0)]
    max_output_tokens: Annotated[int, Field(gt=0)]
    # How many times the analyse tool may be used. Set exactly when the tool is allowed.
    analysis_runs: Annotated[int, Field(gt=0)] | None = None

    @model_validator(mode="before")
    @classmethod
    def _analysis_tools_go_together(cls, data: object) -> object:
        """A task that allows ``analyse`` allows ``analysis_result`` too: an analysis the
        agent did not wait for can be collected in no other way."""
        if isinstance(data, dict):
            allowed: list[object] = list(data.get("tool_allowlist") or ())
            if "analyse" in allowed and "analysis_result" not in allowed:
                allowed.insert(allowed.index("analyse") + 1, "analysis_result")
                return {**data, "tool_allowlist": allowed}
        return data

    @model_validator(mode="after")
    def _unique_entries(self) -> Task:
        if len(set(self.input_files)) != len(self.input_files):
            raise ValueError("input_files contains duplicates")
        if len(set(self.tags)) != len(self.tags):
            raise ValueError("tags contains duplicates")
        if TAG_REAL_ASSEMBLY in self.tags and self.dataset is None:
            raise ValueError("a real-assembly task must name the dataset it comes from")
        if len(set(self.tool_allowlist)) != len(self.tool_allowlist):
            raise ValueError("tool_allowlist contains duplicates")
        if ("analyse" in self.tool_allowlist) != (self.analysis_runs is not None):
            raise ValueError("analysis_runs must be set exactly when the analyse tool is allowed")
        return self


class CheckSpec(BaseModel):
    """One check of a grader config: which verifier to run and how."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: Identifier
    verifier: Annotated[str, Field(min_length=1)]
    params: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])
    hard_gate: bool


class GraderConfig(BaseModel):
    """The ordered checks for one task. Lives under ``hidden/``; never shown to the agent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canary: Canary
    checks: Annotated[tuple[CheckSpec, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _validate_checks(self) -> GraderConfig:
        names = [c.name for c in self.checks]
        if len(set(names)) != len(names):
            raise ValueError("check names must be unique")
        if not any(c.hard_gate for c in self.checks):
            raise ValueError("a grader config needs at least one hard gate")
        return self

    @property
    def hard_gates(self) -> tuple[CheckSpec, ...]:
        return tuple(c for c in self.checks if c.hard_gate)

    @property
    def soft_checks(self) -> tuple[CheckSpec, ...]:
        return tuple(c for c in self.checks if not c.hard_gate)


class BundleManifest(BaseModel):
    """``bundle.json``: identifies a task bundle and pins its contents."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canary: Canary
    name: Identifier
    version: Annotated[str, Field(pattern=r"^\d+\.\d+\.\d+$")]
    checksum: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
