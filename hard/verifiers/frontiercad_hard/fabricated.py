"""Checks on a weldment: a part handed in as its separate pieces, as a shop would cut them.

``cut_from_plate``: every solid in the file is one piece of flat plate of a stocked
thickness, cut square through (two flat parallel faces of the same outline, any outline);
no two pieces pass into one another; and the pieces hang together through joints, a joint
being flat face on flat face over at least ``min_joint_mm2``. Plates that meet at an angle
other than a right angle or flat on one another therefore have no joint: a square-cut
edge only lies flat on a face it is square to.

``carries_loads_welded``: ``carries_loads`` on the pieces fused into one body, which is
what full welds along every joint make of them.
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping
from functools import reduce
from itertools import combinations
from pathlib import Path

import cadquery as cq
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from frontiercad.geometry.model import SolidModel
from frontiercad.verifiers.base import CandidateError, CheckResult, Verifier
from frontiercad.verifiers.loads import CarriesLoads

FLAT = 1e-6  # how far from parallel two unit normals may be
SAME_AREA = 0.002  # the two faces of a plate, and its volume against area x thickness
ON_ONE_PLANE_MM = 0.02


class PlateParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    thicknesses_mm: tuple[float, ...] = Field(min_length=1)
    thickness_tolerance_mm: float = Field(gt=0.0)
    max_pieces: int = Field(gt=0)
    min_joint_mm2: float = Field(gt=0.0)
    max_common_volume_mm3: float = Field(ge=0.0)


def flat_faces(solid: cq.Shape) -> list[tuple[cq.Face, np.ndarray, np.ndarray]]:
    """Each flat face of the solid with its outward normal and a point on it."""
    found = []
    for face in solid.Faces():
        if face.geomType() == "PLANE":
            centre = face.Center()
            found.append(
                (face, np.array(face.normalAt(centre).toTuple()), np.array(centre.toTuple()))
            )
    return found


def plate_thickness(solid: cq.Shape) -> float | None:
    """The thickness of the solid if it is a flat plate cut square through, else nothing."""
    faces = sorted(flat_faces(solid), key=lambda f: -f[0].Area())
    if len(faces) < 2:
        return None
    (top, n_top, p_top), (bottom, n_bottom, p_bottom) = faces[:2]
    if float(n_top @ n_bottom) > -1 + FLAT:
        return None
    thickness = abs(float((p_top - p_bottom) @ n_top))
    area = top.Area()
    if abs(bottom.Area() - area) > SAME_AREA * area:
        return None
    if abs(solid.Volume() - area * thickness) > SAME_AREA * area * thickness:
        return None
    return thickness


def joint_area(a: cq.Shape, b: cq.Shape) -> float:
    """The area over which a flat face of ``a`` lies on a flat face of ``b``."""
    box_a, box_b = a.BoundingBox(), b.BoundingBox()
    apart = (
        box_a.xmin > box_b.xmax + 1 or box_b.xmin > box_a.xmax + 1
        or box_a.ymin > box_b.ymax + 1 or box_b.ymin > box_a.ymax + 1
        or box_a.zmin > box_b.zmax + 1 or box_b.zmin > box_a.zmax + 1
    )  # fmt: skip
    if apart:
        return 0.0
    total = 0.0
    for face_a, n_a, p_a in flat_faces(a):
        for face_b, n_b, p_b in flat_faces(b):
            if float(n_a @ n_b) > -1 + FLAT or abs(float((p_b - p_a) @ n_a)) > ON_ONE_PLANE_MM:
                continue
            total += sum(f.Area() for f in face_a.intersect(face_b).Faces())
    return total


def hangs_together(count: int, joints: list[tuple[int, int]]) -> bool:
    reached, edge = {0}, [0]
    while edge:
        at = edge.pop()
        for i, j in joints:
            other = j if i == at else i if j == at else None
            if other is not None and other not in reached:
                reached.add(other)
                edge.append(other)
    return len(reached) == count


class CutFromPlate(Verifier):
    @property
    def name(self) -> str:
        return "cut_from_plate"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = PlateParams.model_validate(params)
        pieces = self.load_candidate(candidate_step_path).shape.Solids()
        problems: list[str] = []
        if len(pieces) > parsed.max_pieces:
            problems.append(f"{len(pieces)} pieces")
        thicknesses: list[float | None] = []
        for i, piece in enumerate(pieces):
            found = plate_thickness(piece)
            thicknesses.append(found)
            if found is None:
                problems.append(f"piece {i} is not a flat plate cut square through")
            elif min(abs(found - t) for t in parsed.thicknesses_mm) > parsed.thickness_tolerance_mm:
                problems.append(f"piece {i} is {found:.3f} mm thick")
        worst_common, joints, smallest = 0.0, [], None
        for (i, a), (j, b) in combinations(enumerate(pieces), 2):
            if not SolidModel(a).boxes_overlap(SolidModel(b), margin=1.0):
                continue
            common = SolidModel(a).common_volume(SolidModel(b))
            worst_common = max(worst_common, common)
            if common > parsed.max_common_volume_mm3:
                problems.append(f"pieces {i} and {j} pass into one another")
            area = joint_area(a, b)
            if area >= parsed.min_joint_mm2:
                joints.append((i, j))
                smallest = area if smallest is None else min(smallest, area)
        if pieces and not hangs_together(len(pieces), joints):
            problems.append("the pieces are not all joined")
        return CheckResult(
            name=self.name,
            passed=not problems,
            measured={
                "pieces": len(pieces),
                "thicknesses_mm": thicknesses,  # type: ignore[dict-item]
                "joints": len(joints),
                "smallest_joint_mm2": smallest,
                "largest_common_volume_mm3": worst_common,
            },
            expected={
                "thicknesses_mm": list(parsed.thicknesses_mm),
                "max_pieces": parsed.max_pieces,
                "min_joint_mm2": parsed.min_joint_mm2,
            },
            details="; ".join(problems),
        )


def welded(pieces: list[cq.Shape]) -> cq.Shape:
    """The pieces as one body."""
    body = reduce(lambda a, b: a.fuse(b), pieces).clean()
    if len(body.Solids()) != 1:
        raise CandidateError(
            f"welded together the pieces make {len(body.Solids())} bodies, not one"
        )
    return body


class CarriesLoadsWelded(Verifier):
    @property
    def name(self) -> str:
        return "carries_loads_welded"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        body = welded(self.load_candidate(candidate_step_path).shape.Solids())
        with tempfile.TemporaryDirectory() as tmp:
            fused = Path(tmp) / "welded.step"
            SolidModel.from_cadquery(body).to_step(fused)
            result = CarriesLoads().run(fused, hidden_dir, params)
        return result.model_copy(update={"name": self.name})


VERIFIERS = [CutFromPlate(), CarriesLoadsWelded()]
