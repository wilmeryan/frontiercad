"""MaterialPresent: the part has material where the hidden keep-in volumes require it."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from frontiercad.geometry import SolidModel
from frontiercad.tasks.models import FileName
from frontiercad.verifiers.base import CheckResult, Verifier


class MaterialPresentParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    others: tuple[FileName, ...] = Field(min_length=1)
    min_fraction: float = Field(default=0.999, gt=0.0, le=1.0)


class MaterialPresent(Verifier):
    """Passes when the part fills at least ``min_fraction`` of the volume of each STEP
    file in ``others`` (looked up in the hidden directory). The counterpart of
    ``no_interference``: that one forbids material, this one requires it."""

    @property
    def name(self) -> str:
        return "material_present"

    def run(
        self,
        candidate_step_path: Path,
        hidden_dir: Path,
        params: Mapping[str, JsonValue],
    ) -> CheckResult:
        parsed = MaterialPresentParams.model_validate(params)
        candidate = self.load_candidate(candidate_step_path)
        fractions: dict[str, JsonValue] = {}
        passed = True
        for other in parsed.others:
            keep_in = SolidModel.from_step(hidden_dir / other)
            filled = candidate.common_volume(keep_in) / keep_in.volume
            fractions[other] = filled
            passed = passed and filled >= parsed.min_fraction
        return CheckResult(
            name=self.name,
            passed=passed,
            measured=fractions,
            expected={"min_fraction": parsed.min_fraction},
        )
