"""PipeRoutes: a set of pipes, each one solid, joins the right ports as proper pipes."""

from __future__ import annotations

import math
from collections.abc import Mapping
from itertools import combinations
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from frontiercad.geometry import SolidModel, Vec3, measure_tube
from frontiercad.verifiers.base import CheckResult, Verifier


class PortSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    point: Vec3
    direction: Vec3  # the way the pipe leaves the port


class PipeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    diameter_mm: float = Field(gt=0.0)
    ends: tuple[PortSpec, PortSpec]
    straight_mm: float = Field(gt=0.0)
    min_bend_radius_mm: float = Field(gt=0.0)
    clearance_mm: float = Field(ge=0.0)
    max_z_mm: float | None = None


class PipeRoutesParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pipes: tuple[PipeSpec, ...] = Field(min_length=1)
    max_total_length_mm: float | None = None
    allowance_mm: float = Field(default=0.02, ge=0.0)
    section_tolerance: float = Field(default=0.01, gt=0.0)
    min_end_fill: float = Field(default=0.999, gt=0.0, le=1.0)
    max_kink_deg: float = Field(default=1.0, ge=0.0)


class PipeRoutes(Verifier):
    """Passes when, for every pipe in ``pipes``, one solid of the candidate

    - fills the straight length ``straight_mm`` out of both of the pipe's ports,
    - is a round bar of the pipe's diameter along a smooth centreline whose radius is
      nowhere below ``min_bend_radius_mm``, with flat ends on the two ports only,
    - stays at or below ``max_z_mm`` where that is given,

    and every two pipes are at least the larger of their two ``clearance_mm`` apart,
    and the centreline lengths add up to at most ``max_total_length_mm``. Distances and
    radii are allowed ``allowance_mm`` of error.
    """

    @property
    def name(self) -> str:
        return "pipe_routes"

    def run(
        self,
        candidate_step_path: Path,
        hidden_dir: Path,
        params: Mapping[str, JsonValue],
    ) -> CheckResult:
        parsed = PipeRoutesParams.model_validate(params)
        solids = self.load_candidate(candidate_step_path).solids()
        failures: list[str] = []
        measured: dict[str, JsonValue] = {}
        routed: dict[str, SolidModel] = {}
        claimed: dict[int, str] = {}
        total_length = 0.0

        for pipe in parsed.pipes:
            radius = pipe.diameter_mm / 2.0
            index = self._solid_joining(solids, pipe, parsed)
            if index is None:
                failures.append(f"{pipe.name}: no single solid fills both port ends")
                continue
            if index in claimed:
                failures.append(f"{pipe.name}: shares a solid with {claimed[index]}")
                continue
            claimed[index] = pipe.name
            solid = routed[pipe.name] = solids[index]
            tube = measure_tube(solid)
            length = solid.volume / (math.pi * radius**2)
            total_length += length
            top = solid.bounding_box.max[2]
            measured[pipe.name] = {
                "length_mm": length,
                "section_radius_mm": [tube.section_radius_min, tube.section_radius_max],
                "min_bend_radius_mm": tube.min_bend_radius,
                "max_kink_deg": tube.max_kink_deg,
                "flat_faces": len(tube.flat_faces),
                "top_z_mm": top,
            }
            slack = radius * parsed.section_tolerance
            if len(tube.flat_faces) != 2 or any(
                abs(face.area - math.pi * radius**2) > 2.0 * math.pi * radius * slack
                for face in tube.flat_faces
            ):
                failures.append(f"{pipe.name}: not exactly two flat ends of the pipe's section")
            if tube.section_radius_min < radius - slack or tube.section_radius_max > radius + slack:
                failures.append(f"{pipe.name}: the section is not the pipe's diameter throughout")
            if (
                tube.min_bend_radius is not None
                and tube.min_bend_radius < pipe.min_bend_radius_mm - parsed.allowance_mm
            ):
                failures.append(f"{pipe.name}: bend radius below the minimum")
            if tube.max_kink_deg > parsed.max_kink_deg:
                failures.append(f"{pipe.name}: the centreline has a sharp corner")
            if pipe.max_z_mm is not None and top > pipe.max_z_mm + parsed.allowance_mm:
                failures.append(f"{pipe.name}: rises above its height limit")

        gaps: dict[str, JsonValue] = {}
        by_name = {pipe.name: pipe for pipe in parsed.pipes}
        for first, second in combinations(routed, 2):
            need = max(by_name[first].clearance_mm, by_name[second].clearance_mm)
            gap = routed[first].distance(routed[second])
            if gap < need - parsed.allowance_mm:
                gaps[f"{first}|{second}"] = gap
                failures.append(f"{first} and {second}: closer than {need} mm")
        if parsed.max_total_length_mm is not None and total_length > parsed.max_total_length_mm:
            failures.append("total length over the limit")

        measured["total_length_mm"] = total_length
        measured["gaps_too_small_mm"] = gaps
        measured["failures"] = list(failures[:40])
        return CheckResult(
            name=self.name,
            passed=not failures,
            measured=measured,
            expected={"max_total_length_mm": parsed.max_total_length_mm},
            details=f"{len(failures)} failure(s)",
        )

    @staticmethod
    def _solid_joining(
        solids: list[SolidModel], pipe: PipeSpec, parsed: PipeRoutesParams
    ) -> int | None:
        """Index of the solid that fills the straight length out of both ports."""
        radius = pipe.diameter_mm / 2.0 - parsed.allowance_mm
        stubs = [
            SolidModel.cylinder(end.point, end.direction, radius, pipe.straight_mm)
            for end in pipe.ends
        ]
        for index, solid in enumerate(solids):
            if all(
                solid.boxes_overlap(stub)
                and solid.common_volume(stub) >= parsed.min_end_fill * stub.volume
                for stub in stubs
            ):
                return index
        return None
