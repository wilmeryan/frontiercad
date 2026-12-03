"""HoleAxesAligned: the part has holes coaxial with the required axes."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from frontiercad.geometry import CylinderFace, Vec3
from frontiercad.verifiers.base import CheckResult, Verifier


class AxisSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    point: Vec3
    direction: Vec3


class HoleAxesAlignedParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    axes: tuple[AxisSpec, ...] = Field(min_length=1)
    position_tolerance_mm: float = Field(default=0.05, ge=0.0)
    angle_tolerance_deg: float = Field(default=0.5, ge=0.0)
    min_diameter_mm: float | None = Field(default=None, gt=0.0)
    max_diameter_mm: float | None = Field(default=None, gt=0.0)


class HoleAxesAligned(Verifier):
    """Passes when, for every required axis, some cylindrical hole face of the part is
    coaxial with it within the position and angle tolerances and has a diameter in
    the allowed range."""

    @property
    def name(self) -> str:
        return "hole_axes_aligned"

    def run(
        self,
        candidate_step_path: Path,
        hidden_dir: Path,
        params: Mapping[str, JsonValue],
    ) -> CheckResult:
        parsed = HoleAxesAlignedParams.model_validate(params)
        holes = [
            face
            for face in self.load_candidate(candidate_step_path).cylinder_faces()
            if face.is_hole and self._diameter_ok(face, parsed)
        ]
        measured: list[JsonValue] = []
        missing = 0
        for axis in parsed.axes:
            best = self._best_match(holes, axis)
            if best is None:
                measured.append(None)
                missing += 1
                continue
            face, angle, offset = best
            ok = angle <= parsed.angle_tolerance_deg and offset <= parsed.position_tolerance_mm
            missing += 0 if ok else 1
            measured.append(
                {
                    "offset_mm": offset,
                    "angle_deg": angle,
                    "diameter_mm": 2.0 * face.radius,
                    "aligned": ok,
                }
            )
        return CheckResult(
            name=self.name,
            passed=missing == 0,
            measured=measured,
            expected={
                "axes": [
                    {"point": list(a.point), "direction": list(a.direction)} for a in parsed.axes
                ],
                "position_tolerance_mm": parsed.position_tolerance_mm,
                "angle_tolerance_deg": parsed.angle_tolerance_deg,
                "min_diameter_mm": parsed.min_diameter_mm,
                "max_diameter_mm": parsed.max_diameter_mm,
            },
            details=f"{len(parsed.axes) - missing} of {len(parsed.axes)} axes matched",
        )

    @staticmethod
    def _diameter_ok(face: CylinderFace, parsed: HoleAxesAlignedParams) -> bool:
        diameter = 2.0 * face.radius
        return (parsed.min_diameter_mm is None or diameter >= parsed.min_diameter_mm) and (
            parsed.max_diameter_mm is None or diameter <= parsed.max_diameter_mm
        )

    @staticmethod
    def _best_match(
        holes: list[CylinderFace], axis: AxisSpec
    ) -> tuple[CylinderFace, float, float] | None:
        """The hole whose axis is closest to ``axis``: ``(face, angle_deg, offset_mm)``."""
        best: tuple[CylinderFace, float, float] | None = None
        for face in holes:
            angle, offset = face.axis_deviation(axis.point, axis.direction)
            if best is None or (offset, angle) < (best[2], best[1]):
                best = (face, angle, offset)
        return best
