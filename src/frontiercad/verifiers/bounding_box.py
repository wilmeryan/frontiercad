"""BoundingBoxWithin: the part fits inside an axis-aligned envelope."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from frontiercad.geometry import BoundingBox, Vec3
from frontiercad.verifiers.base import CheckResult, Verifier


class BoundingBoxWithinParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min: Vec3
    max: Vec3
    tolerance: float = Field(default=1e-3, ge=0.0)


class BoundingBoxWithin(Verifier):
    """Passes when the candidate's bounding box lies inside the envelope (mm)."""

    @property
    def name(self) -> str:
        return "bounding_box_within"

    def run(
        self,
        candidate_step_path: Path,
        hidden_dir: Path,
        params: Mapping[str, JsonValue],
    ) -> CheckResult:
        parsed = BoundingBoxWithinParams.model_validate(params)
        envelope = BoundingBox(min=parsed.min, max=parsed.max)
        box = self.load_candidate(candidate_step_path).bounding_box
        return CheckResult(
            name=self.name,
            passed=box.within(envelope, parsed.tolerance),
            measured={"min": list(box.min), "max": list(box.max)},
            expected={"min": list(envelope.min), "max": list(envelope.max)},
        )
