"""VolumeWithin: the part's volume lies in a range."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from frontiercad.verifiers.base import CheckResult, Verifier


class VolumeWithinParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_mm3: float | None = Field(default=None, ge=0.0)
    max_mm3: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def _has_a_bound(self) -> VolumeWithinParams:
        if self.min_mm3 is None and self.max_mm3 is None:
            raise ValueError("give min_mm3, max_mm3 or both")
        return self


class VolumeWithin(Verifier):
    """Passes when ``min_mm3 <= volume <= max_mm3`` (either bound may be omitted)."""

    @property
    def name(self) -> str:
        return "volume_within"

    def run(
        self,
        candidate_step_path: Path,
        hidden_dir: Path,
        params: Mapping[str, JsonValue],
    ) -> CheckResult:
        parsed = VolumeWithinParams.model_validate(params)
        volume = self.load_candidate(candidate_step_path).volume
        passed = (parsed.min_mm3 is None or volume >= parsed.min_mm3) and (
            parsed.max_mm3 is None or volume <= parsed.max_mm3
        )
        return CheckResult(
            name=self.name,
            passed=passed,
            measured=volume,
            expected={"min_mm3": parsed.min_mm3, "max_mm3": parsed.max_mm3},
        )
