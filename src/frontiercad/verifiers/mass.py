"""MassBelow: volume times density stays under a cap."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from frontiercad.verifiers.base import CheckResult, Verifier

MM3_PER_M3 = 1e9


class MassBelowParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    density_kg_per_m3: float = Field(gt=0.0)
    max_mass_kg: float = Field(gt=0.0)


class MassBelow(Verifier):
    """Passes when the mass at the given density does not exceed ``max_mass_kg``."""

    @property
    def name(self) -> str:
        return "mass_below"

    def run(
        self,
        candidate_step_path: Path,
        hidden_dir: Path,
        params: Mapping[str, JsonValue],
    ) -> CheckResult:
        parsed = MassBelowParams.model_validate(params)
        volume = self.load_candidate(candidate_step_path).volume
        mass = volume / MM3_PER_M3 * parsed.density_kg_per_m3
        return CheckResult(
            name=self.name,
            passed=mass <= parsed.max_mass_kg,
            measured=mass,
            expected={"max_mass_kg": parsed.max_mass_kg},
            details=f"density {parsed.density_kg_per_m3} kg/m^3",
        )
