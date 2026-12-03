"""NoInterference: the part does not overlap the hidden reference geometry."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from frontiercad.geometry import SolidModel
from frontiercad.tasks.models import FileName
from frontiercad.verifiers.base import CheckResult, Verifier


class NoInterferenceParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    others: tuple[FileName, ...] = Field(min_length=1)
    max_common_volume_mm3: float = Field(default=1e-3, ge=0.0)


class NoInterference(Verifier):
    """Passes when the volume shared with each STEP file in ``others`` (looked up in
    the hidden directory) is at most ``max_common_volume_mm3``."""

    @property
    def name(self) -> str:
        return "no_interference"

    def run(
        self,
        candidate_step_path: Path,
        hidden_dir: Path,
        params: Mapping[str, JsonValue],
    ) -> CheckResult:
        parsed = NoInterferenceParams.model_validate(params)
        candidate = self.load_candidate(candidate_step_path)
        volumes: dict[str, JsonValue] = {}
        passed = True
        for other in parsed.others:
            common = candidate.common_volume(SolidModel.from_step(hidden_dir / other))
            volumes[other] = common
            passed = passed and common <= parsed.max_common_volume_mm3
        return CheckResult(
            name=self.name,
            passed=passed,
            measured=volumes,
            expected={"max_common_volume_mm3": parsed.max_common_volume_mm3},
        )
