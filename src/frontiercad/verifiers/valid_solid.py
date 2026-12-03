"""ValidSolid: the deliverable is a readable, valid, closed solid."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from frontiercad.verifiers.base import CandidateError, CheckResult, Verifier


class ValidSolidParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    solid_count: int = Field(default=1, gt=0)
    allow_enclosed_voids: bool = True


class ValidSolid(Verifier):
    """Passes when the STEP file loads, is topologically valid and holds the expected
    number of solids, each with positive volume. With ``allow_enclosed_voids`` false, no
    solid may have a cavity sealed off from the outside."""

    @property
    def name(self) -> str:
        return "valid_solid"

    def run(
        self,
        candidate_step_path: Path,
        hidden_dir: Path,
        params: Mapping[str, JsonValue],
    ) -> CheckResult:
        parsed = ValidSolidParams.model_validate(params)
        expected: JsonValue = {"solids": parsed.solid_count, "valid": True}
        try:
            model = self.load_candidate(candidate_step_path)
        except CandidateError as exc:
            return CheckResult(name=self.name, passed=False, expected=expected, details=str(exc))
        solids = model.solid_count
        valid = model.is_valid
        volume = model.volume
        voids = sum(len(solid.shape.Shells()) - 1 for solid in model.solids())
        passed = solids == parsed.solid_count and valid and volume > 0.0
        passed = passed and (parsed.allow_enclosed_voids or voids == 0)
        return CheckResult(
            name=self.name,
            passed=passed,
            measured={
                "solids": solids,
                "valid": valid,
                "volume_mm3": volume,
                "enclosed_voids": voids,
            },
            expected=expected,
        )
