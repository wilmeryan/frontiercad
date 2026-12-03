"""SolidsDoNotOverlap: no two parts of a candidate assembly occupy the same space."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from frontiercad.verifiers.base import CheckResult, Verifier


class SolidsDoNotOverlapParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_common_volume_mm3: float = Field(default=1e-3, ge=0.0)


class SolidsDoNotOverlap(Verifier):
    """Passes when every pair of solids in the candidate shares at most
    ``max_common_volume_mm3``. Touching is allowed."""

    @property
    def name(self) -> str:
        return "solids_do_not_overlap"

    def run(
        self,
        candidate_step_path: Path,
        hidden_dir: Path,
        params: Mapping[str, JsonValue],
    ) -> CheckResult:
        parsed = SolidsDoNotOverlapParams.model_validate(params)
        solids = self.load_candidate(candidate_step_path).solids()
        overlapping: list[JsonValue] = []
        for (i, first), (j, second) in combinations(enumerate(solids), 2):
            if not first.boxes_overlap(second):
                continue
            shared = first.common_volume(second)
            if shared > parsed.max_common_volume_mm3:
                overlapping.append({"solids": [i, j], "common_volume_mm3": shared})
        return CheckResult(
            name=self.name,
            passed=not overlapping,
            measured={"solids": len(solids), "overlapping_pairs": overlapping[:20]},
            expected={"max_common_volume_mm3": parsed.max_common_volume_mm3},
            details=f"{len(overlapping)} overlapping pair(s)",
        )
