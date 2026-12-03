"""Sweep checks: parts run against each other through a motion without jamming.

``rotation_sweep`` runs the candidate against a hidden part. ``mechanism_sweep`` runs
two groups of solids inside a candidate assembly against each other.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from frontiercad.geometry import SolidModel
from frontiercad.tasks.models import FileName
from frontiercad.verifiers.base import CheckResult, Verifier
from frontiercad.verifiers.holes import AxisSpec


class SweepParams(BaseModel):
    """The motion: the driver turns from ``start_deg`` to ``end_deg`` in ``steps``
    equal steps and the driven side turns by ``ratio`` times the same angle (0 keeps
    it still; a gear pair uses minus the tooth ratio).

    At every position the two sides may share at most ``max_common_volume_mm3``. With
    ``play_deg`` set, the driven side must also be held by the driver: turned a further
    ``play_deg`` either way, with the driver still, it must overlap the driver by more
    than ``min_contact_volume_mm3``. That is what separates teeth that mesh from teeth
    that merely miss each other."""

    model_config = ConfigDict(extra="forbid")

    ratio: float
    start_deg: float = 0.0
    end_deg: float
    steps: int = Field(gt=0)
    max_common_volume_mm3: float = Field(default=1e-3, ge=0.0)
    play_deg: float | None = Field(default=None, gt=0.0)
    min_contact_volume_mm3: float = Field(default=1e-2, gt=0.0)


def sweep(
    name: str,
    driver: SolidModel,
    driver_axis: AxisSpec,
    driven: SolidModel,
    driven_axis: AxisSpec,
    params: SweepParams,
) -> CheckResult:
    """Run the motion of ``params`` and report the worst overlap and any loose position."""

    def overlap(driven_angle: float, placed_driver: SolidModel) -> float:
        turned = driven.rotated(driven_axis.point, driven_axis.direction, driven_angle)
        return turned.common_volume(placed_driver)

    worst_overlap, worst_angle = 0.0, params.start_deg
    loose: list[float] = []
    for step in range(params.steps + 1):
        angle = params.start_deg + (params.end_deg - params.start_deg) * step / params.steps
        placed = driver.rotated(driver_axis.point, driver_axis.direction, angle)
        shared = overlap(params.ratio * angle, placed)
        if shared > worst_overlap:
            worst_overlap, worst_angle = shared, angle
        if params.play_deg is not None and any(
            overlap(params.ratio * angle + play, placed) <= params.min_contact_volume_mm3
            for play in (params.play_deg, -params.play_deg)
        ):
            loose.append(angle)
    return CheckResult(
        name=name,
        passed=worst_overlap <= params.max_common_volume_mm3 and not loose,
        measured={
            "max_common_volume_mm3": worst_overlap,
            "at_deg": worst_angle,
            "positions": params.steps + 1,
            "loose_positions": len(loose),
            "first_loose_at_deg": loose[0] if loose else None,
        },
        expected={
            "max_common_volume_mm3": params.max_common_volume_mm3,
            "play_deg": params.play_deg,
        },
    )


class RotationSweepParams(SweepParams):
    other: FileName
    other_axis: AxisSpec
    candidate_axis: AxisSpec


class RotationSweep(Verifier):
    """The hidden part ``other`` drives about ``other_axis``; the candidate is driven
    about ``candidate_axis``. See :class:`SweepParams` for the motion and the test."""

    @property
    def name(self) -> str:
        return "rotation_sweep"

    def run(
        self,
        candidate_step_path: Path,
        hidden_dir: Path,
        params: Mapping[str, JsonValue],
    ) -> CheckResult:
        parsed = RotationSweepParams.model_validate(params)
        candidate = self.load_candidate(candidate_step_path)
        other = SolidModel.from_step(hidden_dir / parsed.other)
        return sweep(self.name, other, parsed.other_axis, candidate, parsed.candidate_axis, parsed)


class MechanismSweepParams(SweepParams):
    driver_axis: AxisSpec
    driven_axis: AxisSpec
    on_axis_tolerance_mm: float = Field(default=0.5, gt=0.0)


class MechanismSweep(Verifier):
    """For a candidate assembly. The solids whose centre of mass lies on ``driver_axis``
    (within ``on_axis_tolerance_mm``) turn together as the driver, those on
    ``driven_axis`` as the driven side. Fails if either axis carries no solid. See
    :class:`SweepParams` for the motion and the test."""

    @property
    def name(self) -> str:
        return "mechanism_sweep"

    def run(
        self,
        candidate_step_path: Path,
        hidden_dir: Path,
        params: Mapping[str, JsonValue],
    ) -> CheckResult:
        parsed = MechanismSweepParams.model_validate(params)
        solids = self.load_candidate(candidate_step_path).solids()
        groups: list[SolidModel] = []
        for axis in (parsed.driver_axis, parsed.driven_axis):
            members = [
                solid
                for solid in solids
                if solid.distance_to_axis(axis.point, axis.direction) <= parsed.on_axis_tolerance_mm
            ]
            if not members:
                return CheckResult(
                    name=self.name,
                    passed=False,
                    measured={"solids_on_axis": 0, "axis_point": list(axis.point)},
                    details="no solid is centred on this axis",
                )
            groups.append(SolidModel.from_solids(members))
        return sweep(
            self.name, groups[0], parsed.driver_axis, groups[1], parsed.driven_axis, parsed
        )
