"""FaceTypeCounts: bounds on how many faces of each surface type the part has."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from frontiercad.geometry import SURFACE_TYPES
from frontiercad.verifiers.base import CheckResult, Verifier


class FaceTypeCountsParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min: dict[str, int] = Field(default_factory=dict[str, int])
    max: dict[str, int] = Field(default_factory=dict[str, int])

    @model_validator(mode="after")
    def _known_types(self) -> FaceTypeCountsParams:
        unknown = (set(self.min) | set(self.max)) - set(SURFACE_TYPES)
        if unknown:
            raise ValueError(f"unknown surface types: {sorted(unknown)}")
        if not self.min and not self.max:
            raise ValueError("give at least one bound")
        return self


class FaceTypeCounts(Verifier):
    """Passes when each listed surface type's face count is within its bounds."""

    @property
    def name(self) -> str:
        return "face_type_counts"

    def run(
        self,
        candidate_step_path: Path,
        hidden_dir: Path,
        params: Mapping[str, JsonValue],
    ) -> CheckResult:
        parsed = FaceTypeCountsParams.model_validate(params)
        counts = self.load_candidate(candidate_step_path).face_type_counts()
        passed = all(counts[kind] >= bound for kind, bound in parsed.min.items()) and all(
            counts[kind] <= bound for kind, bound in parsed.max.items()
        )
        measured: dict[str, JsonValue] = dict(counts)
        return CheckResult(
            name=self.name,
            passed=passed,
            measured=measured,
            expected={"min": dict(parsed.min), "max": dict(parsed.max)},
        )
