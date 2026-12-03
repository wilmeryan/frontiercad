"""Checks on a delivered assembly built from a real, published one. Experimental.

The agent hands in one STEP file holding every part of a sub-assembly, each as a solid in
its place. Most parts must come back exactly as they were given ("fixed" parts); a few
may be changed or replaced.

``parts_unchanged``: every fixed solid is in the delivery, same shape and same place, and
the number of other solids is within the stated range. This is what stops a delivery
that makes room by deleting, shaving, moving or merging parts it was not asked to touch.

``no_new_overlap``: no changed solid enters a fixed solid or another changed solid. For
each pair the check measures how deep the surface of one sits inside the other, and over
what area. Real models overlap where a press fit or a thread is drawn solid, so a fixed
solid may carry an allowance: the depth and area measured in the original, and never more.
Pairs of fixed solids are not tested: they are as the original has them.

The measure is taken on triangle meshes, not on the exact shapes. One exact intersection
between two parts of a real assembly took over eight minutes; the mesh measure takes
well under a second. Its limits: an overlap shallower than ``max_depth_mm`` (0.03 mm) or
smaller than the sample spacing (0.5 mm) across is not seen.

Some tasks let listed fixed solids be moved, never reshaped ("movable"): each must come
back as the same solid, slid and turned in the plane across the X axis (the generator
turns the assembly so its shafts lie along X). ``joints_hold`` then checks the links
between moved solids (a belt still on its two shafts, a screw still in its part),
``still_seated`` that every part that sat on the changed part still does,
``running_clearance`` that turning parts stay clear of it, and ``rework_is_local`` that
the changed part is as the original away from the moved solids.

``fasteners_drivable``: every listed screw can still be reached by a straight driver along
its axis, with the free run in front of its head that the original has. Exact shapes.
``threads_hold``: every listed screw still has its thread in the changed part's material.
``stays_near``: a part that has to sit near another does.
``walls_hold``: the changed part has no thin wall that the original does not have.

Solids are matched by shape, not by name, so the order and naming of the delivery do
not matter. See REAL_ASSEMBLY_TASKS.md, section 6.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import cadquery as cq
import numpy as np
import trimesh
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.BRepTools import BRepTools
from OCP.gp import gp_Pnt
from OCP.GProp import GProp_GProps
from pydantic import BaseModel, ConfigDict, Field, JsonValue
from scipy.spatial import KDTree
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkDoubleArray, vtkIdList, vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance
from vtkmodules.vtkFiltersGeneral import vtkOBBTree

from frontiercad.geometry.model import SolidModel
from frontiercad.tasks.models import FileName
from frontiercad.verifiers.base import CheckResult, Verifier

SURFACE_SAMPLES = 24  # points of each solid's surface tested against its match, each way
# How far a mesh may sit from the surface it stands for. Was 0.01 until 17 Nov 2026: with limits of 0.03 to 0.06 mm and a 90 % seat share
# that gave two false failures in eleven attempts (a copied feature turned a few degrees read 0.08 mm deeper and 5 % less seated).
# At 0.0025 every verdict of that night was stable. Baselines measured at 0.01 must be measured again.
MESH_TOLERANCE_MM = 0.0025
CONFIRM_AT_MOST = 300  # flagged points of one surface put to the winding-number test
SAMPLE_EDGE_MM = 0.5  # spacing of the surface samples tested for being inside another solid

# One read per file per process: both checks need the same matching.
_MATCHINGS: dict[tuple[str, int, str, int, str], Matching] = {}


@dataclass(frozen=True)
class Fingerprint:
    """Numbers that two copies of one solid in one place share: volume, area, centre of
    mass and the six second moments about the centre of mass.

    No bounding box: the kernel's box of a solid changes by hundredths of a millimetre
    once that solid, or another copy of the same part, has been meshed, and that made
    206 of the 354 untouched parts of a real assembly fail to match themselves."""

    volume: float
    area: float
    centre: tuple[float, float, float]  # mm
    moments: tuple[float, ...]  # mm^5

    @classmethod
    def of(cls, solid: SolidModel) -> Fingerprint:
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(solid.shape.wrapped, props)
        m = props.MatrixOfInertia()
        centre = props.CentreOfMass()
        return cls(
            volume=props.Mass(),
            area=solid.surface_area,
            centre=(centre.X(), centre.Y(), centre.Z()),
            moments=tuple(
                m.Value(i, j) for i, j in ((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3))
            ),
        )

    def same_as(self, other: Fingerprint, length_tol_mm: float) -> bool:
        if abs(self.volume - other.volume) > max(1e-3, 1e-6 * self.volume):
            return False
        if abs(self.area - other.area) > max(1e-2, 1e-6 * self.area):
            return False
        if any(abs(a - b) > length_tol_mm for a, b in zip(self.centre, other.centre, strict=True)):
            return False
        # A shift of the tolerance changes a second moment by about volume * size * shift.
        size = max(self.volume, 1e-9) ** (1.0 / 3.0)
        largest = max(abs(m) for m in self.moments)
        moment_tol = max(1e-6 * largest, 4.0 * self.volume * size * length_tol_mm)
        return all(
            abs(a - b) <= moment_tol for a, b in zip(self.moments, other.moments, strict=True)
        )


def _same_when_moved(a: Fingerprint, b: Fingerprint, length_tol_mm: float) -> bool:
    """What a slide and a turn across X keep: volume, area, the centre's X, the moment
    about X and the sum of the other two."""
    size = max(a.volume, 1e-9) ** (1.0 / 3.0)
    moment_tol = max(1e-6 * max(abs(m) for m in a.moments), 4.0 * a.volume * size * length_tol_mm)
    return (
        abs(a.volume - b.volume) <= max(1e-3, 1e-6 * a.volume)
        and abs(a.area - b.area) <= max(1e-2, 1e-6 * a.area)
        and abs(a.centre[0] - b.centre[0]) <= length_tol_mm
        and abs(a.moments[0] - b.moments[0]) <= moment_tol
        and abs(a.moments[1] + a.moments[2] - b.moments[1] - b.moments[2]) <= 2.0 * moment_tol
    )


def _surface_points(solid: SolidModel, count: int) -> np.ndarray:
    vertices, _ = solid.triangles(tolerance=0.05, angular_tolerance=0.3)
    points = np.asarray(vertices, dtype=float)
    if len(points) <= count:
        return points
    return points[np.linspace(0, len(points) - 1, count).astype(int)]


def _furthest_from(points: np.ndarray, solid: SolidModel) -> float:
    """The largest distance from any of ``points`` to the surface of ``solid``."""
    worst = 0.0
    # The faces, not the solid: a point inside a solid measures zero to the solid.
    faces = cq.Compound.makeCompound(solid.shape.Faces()).wrapped
    for x, y, z in points:
        vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(float(x), float(y), float(z))).Vertex()
        measured = BRepExtrema_DistShapeShape(vertex, faces)
        worst = max(worst, measured.Value() if measured.IsDone() else float("inf"))
    return worst


def same_solid(a: SolidModel, b: SolidModel, length_tol_mm: float) -> bool:
    """Surface points of each lie on the other, to within the tolerance."""
    return (
        _furthest_from(_surface_points(a, SURFACE_SAMPLES), b) <= length_tol_mm
        and _furthest_from(_surface_points(b, SURFACE_SAMPLES), a) <= length_tol_mm
    )


ANY_TURN = -1.0


@dataclass(frozen=True)
class Pose:
    """A slide and a turn across X: a point goes to ``turn(point - start) + end``."""

    angle: float  # radians, right-handed about +X
    start: tuple[float, float]  # (y, z) of the solid's centre of mass in the original
    end: tuple[float, float]  # the same in the delivery
    # A solid that looks the same after a turn cannot say how far it was turned. 0: it can
    # (no such turn); a positive angle: the same every that much; ANY_TURN: round.
    period: float = 0.0

    def of(self, point: tuple[float, float], angle: float | None = None) -> np.ndarray:
        angle = self.angle if angle is None else angle
        c, sn = np.cos(angle), np.sin(angle)
        y, z = point[0] - self.start[0], point[1] - self.start[1]
        return np.array([c * y - sn * z + self.end[0], sn * y + c * z + self.end[1]])

    def places(self, point: tuple[float, float]) -> np.ndarray | tuple[np.ndarray, float]:
        """Where the solid may have carried the point: the places, one for each turn it
        cannot tell apart; for a round solid the circle (centre, radius) they lie on."""
        if self.period == ANY_TURN:
            return np.asarray(self.end), float(
                np.hypot(point[0] - self.start[0], point[1] - self.start[1])
            )
        turns = (
            [self.angle]
            if self.period == 0.0
            else self.angle + self.period * np.arange(round(2.0 * np.pi / self.period))
        )
        return np.array([self.of(point, float(turn)) for turn in turns])

    def move(self, solid: SolidModel) -> SolidModel:
        turned = solid.rotated(
            (0.0, self.start[0], self.start[1]), (1.0, 0.0, 0.0), float(np.degrees(self.angle))
        )
        shift = cq.Vector(0.0, self.end[0] - self.start[0], self.end[1] - self.start[1])
        return SolidModel(turned.shape.translate(shift))


STAYS = Pose(0.0, (0.0, 0.0), (0.0, 0.0))


def carried_apart(a: Pose, b: Pose, point: tuple[float, float]) -> float:
    """How far apart the two solids carry the point, at the best of the turns neither can tell apart."""
    here, there = a.places(point), b.places(point)
    if isinstance(here, tuple) and isinstance(there, tuple):
        between = float(np.linalg.norm(here[0] - there[0]))
        return max(0.0, between - here[1] - there[1], abs(here[1] - there[1]) - between)
    if isinstance(here, tuple):
        here, there = there, here
    if isinstance(there, tuple):
        return float(np.abs(np.linalg.norm(here - there[0], axis=1) - there[1]).min())
    return float(np.linalg.norm(here[:, None, :] - there[None, :, :], axis=2).min())


class Joint(BaseModel):
    """Solids ``a`` and ``b`` carry the point ``at`` to the same place (``b`` left out:
    the point stays where the original has it). Two solids on one shaft share a point
    of its axis; two solids fastened together share two points."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    a: int = Field(ge=0)
    b: int | None = Field(default=None, ge=0)
    at: tuple[float, float]  # (y, z), mm, in the original


class Layout(BaseModel):
    """What every check of one task is told about the delivery."""

    model_config = ConfigDict(extra="forbid")

    fixed: FileName  # every solid that may not be reshaped, in its original place
    movable: tuple[int, ...] = ()  # of those, the ones that may be slid and turned across X
    joints: tuple[Joint, ...] = ()
    length_tolerance_mm: float = Field(default=0.01, gt=0.0)
    moved_tolerance_mm: float = Field(
        default=0.03, gt=0.0
    )  # a moved solid against its original, re-placed


@dataclass(frozen=True)
class Matching:
    fixed: list[SolidModel]
    candidate: list[SolidModel]
    found: dict[int, int]  # fixed solid -> the delivered solid that is it
    poses: dict[int, Pose]  # movable fixed solid -> how it was moved
    missing: list[int]  # fixed solids with no match in the delivery
    others: list[int]  # delivered solids that match no fixed solid

    def pose(self, index: int | None) -> Pose:
        return STAYS if index is None else self.poses.get(index, STAYS)


def _pose_between(
    original: SolidModel, here: Fingerprint, delivered: SolidModel, there: Fingerprint, tol: float
) -> Pose | None:
    """The slide and turn that puts ``original`` on ``delivered``, or None. The slide is
    between centres of mass. The turn is searched coarse to fine; of the turns that fit,
    the smallest is taken, so a round part that was only slid reads as not turned. A turn
    fits when every mesh corner of each solid lies on the other: a few points are not
    enough, they let a motor stator pass at a turn that put its screw holes elsewhere."""
    start, end = (here.centre[1], here.centre[2]), (there.centre[1], there.centre[2])
    source, target = Mesh(original), Mesh(delivered)
    few = _surface_points(original, 64)

    def carried(points: np.ndarray, angle: float, back: bool = False) -> np.ndarray:
        c, sn = np.cos(angle), np.sin(-angle if back else angle)
        a, b = (end, start) if back else (start, end)
        y, z = points[:, 1] - a[0], points[:, 2] - a[1]
        return np.column_stack([points[:, 0], c * y - sn * z + b[0], sn * y + c * z + b[1]])

    def off(angle: float) -> float:
        return float(np.abs(target.signed_distance(carried(few, angle))).max())

    def fits(angle: float) -> bool:
        limit = tol + MESH_TOLERANCE_MM
        return (
            float(np.abs(target.signed_distance(carried(source.vertices, angle))).max()) <= limit
            and float(
                np.abs(source.signed_distance(carried(target.vertices, angle, back=True))).max()
            )
            <= limit
        )

    coarse = np.radians(np.arange(-180.0, 180.0, 1.0))
    offs = np.asarray([off(a) for a in coarse])
    dips = [
        i
        for i in range(len(coarse))
        if offs[i] <= offs[i - 1] and offs[i] <= offs[(i + 1) % len(coarse)] and offs[i] < 1.0
    ]
    for i in sorted(dips, key=lambda i: abs(coarse[i])):
        best, span = float(coarse[i]), np.radians(1.0)
        for step in (np.radians(0.05), np.radians(0.0025), np.radians(0.000125)):
            angles = np.arange(best - span, best + span + step / 2, step)
            best = float(angles[int(np.argmin([off(a) for a in angles]))])
            span = 2.0 * step
        if abs(best) < np.radians(0.002) and fits(0.0):
            best = 0.0
        if fits(best):
            pose = Pose(best, start, end)
            if not same_solid(pose.move(original), delivered, tol):
                return None
            if all(fits(best + np.radians(by)) for by in (0.37, 3.3, 7.7)):
                return Pose(best, start, end, ANY_TURN)
            for n in range(72, 1, -1):
                if off(best + 2.0 * np.pi / n) < 0.5 and fits(best + 2.0 * np.pi / n):
                    return Pose(best, start, end, 2.0 * np.pi / n)
            return pose
    return None


def match_fixed(fixed_path: Path, candidate_path: Path, layout: Layout) -> Matching:
    """Pair every fixed solid with the delivered solid that is it. A solid that must stay
    is the same shape in the same place: first by fingerprint, then by points of each
    surface lying on the other. A movable solid is found by what a move keeps, then by
    the slide and turn that put it on the delivered one; among equal movable solids the
    pairing that best keeps the joints is taken."""
    key = (
        str(fixed_path),
        fixed_path.stat().st_mtime_ns,
        str(candidate_path),
        candidate_path.stat().st_mtime_ns,
        layout.model_dump_json(),
    )
    if key in _MATCHINGS:
        return _MATCHINGS[key]
    tol = layout.length_tolerance_mm
    fixed = SolidModel.from_step(fixed_path).solids()
    candidate = SolidModel.from_step(candidate_path).solids()
    # Fingerprints for everything before any solid is meshed.
    prints = [Fingerprint.of(s) for s in candidate]
    wanted = [Fingerprint.of(s) for s in fixed]
    order = np.argsort([p.volume for p in prints])
    volumes = np.asarray([prints[i].volume for i in order])

    def alike(want: Fingerprint) -> list[int]:
        slack = max(1e-3, 1e-6 * want.volume)
        lo, hi = np.searchsorted(volumes, [want.volume - slack, want.volume + slack])
        return [int(order[position]) for position in range(int(lo), int(hi))]

    movable = set(layout.movable)
    found: dict[int, int] = {}
    taken: set[int] = set()
    for index, want in enumerate(wanted):
        if index in movable:
            continue
        for j in alike(want):
            if (
                j not in taken
                and want.same_as(prints[j], tol)
                and same_solid(fixed[index], candidate[j], tol)
            ):
                taken.add(j)
                found[index] = j
                break

    # Movable solids, in classes of equal ones.
    poses: dict[int, Pose] = {}
    classes: list[list[int]] = []
    for index in sorted(movable):
        for members in classes:
            if _same_when_moved(wanted[members[0]], wanted[index], tol):
                members.append(index)
                break
        else:
            classes.append([index])
    for members in sorted(classes, key=len):
        first = wanted[members[0]]
        free = [
            j for j in alike(first) if j not in taken and _same_when_moved(first, prints[j], tol)
        ]
        options = {
            (index, j): pose
            for index in members
            for j in free
            if (
                pose := _pose_between(
                    fixed[index], wanted[index], candidate[j], prints[j], layout.moved_tolerance_mm
                )
            )
            is not None
        }

        def broken(index: int, pose: Pose) -> float:
            """How far this pairing pulls apart the joints whose other side is known."""
            total = 0.0
            for joint in layout.joints:
                if index not in (joint.a, joint.b):
                    continue
                other = joint.b if joint.a == index else joint.a
                if other is None or other in poses or other not in movable:
                    there = STAYS if other is None else poses.get(other, STAYS)
                    total += float(np.linalg.norm(pose.of(joint.at) - there.of(joint.at)))
            return total

        while options:
            (index, j), pose = min(options.items(), key=lambda item: broken(item[0][0], item[1]))
            poses[index], found[index] = pose, j
            taken.add(j)
            options = {k: v for k, v in options.items() if k[0] != index and k[1] != j}
    missing = [index for index in range(len(fixed)) if index not in found]
    others = [j for j in range(len(candidate)) if j not in taken]
    _MATCHINGS.clear()
    _MATCHINGS[key] = Matching(fixed, candidate, found, poses, missing, others)
    return _MATCHINGS[key]


# Lengths are compared to 0.03 mm (every brief says so). A running gap drawn at exactly 0.300 mm read 0.286 on the mesh.
GAP_READING_MM = 0.03


def _sound_triangles(solid: SolidModel) -> tuple[np.ndarray, np.ndarray]:
    """The solid's triangles, none of them reaching outside the solid itself.

    The mesher now and then puts one vertex of a face far off the face (17 Nov 2026: on a delivered shell one triangle of 11 mm2 stood 6 mm
    outside the solid's own box and read as the shell entering the motor). The solid's exact box, taken from its surfaces and not from any
    mesh, tells: if a vertex lies outside it, the solid is meshed again a little coarser, and triangles that still reach out are dropped."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    shape = solid.shape.wrapped
    exact = Bnd_Box()
    BRepTools.Clean_s(shape)
    BRepBndLib.AddOptimal_s(shape, exact, False, False)
    x0, y0, z0, x1, y1, z1 = exact.Get()
    tolerance = MESH_TOLERANCE_MM
    for _attempt in range(4):
        vertices, faces = solid.triangles(tolerance=tolerance, angular_tolerance=0.2)
        vertices, faces = np.asarray(vertices, dtype=float), np.asarray(faces, dtype=np.int64)
        slack = 2.0 * tolerance + 0.01
        out = (
            (vertices < np.array([x0, y0, z0]) - slack)
            | (vertices > np.array([x1, y1, z1]) + slack)
        ).any(axis=1)
        if not out.any():
            return vertices, faces
        BRepTools.Clean_s(shape)
        tolerance *= 1.25
    return vertices, faces[~out[faces].any(axis=1)]


def _finer(solid: SolidModel) -> Mesh:
    """The solid meshed at half the usual tolerance."""
    global MESH_TOLERANCE_MM
    usual = MESH_TOLERANCE_MM
    MESH_TOLERANCE_MM = usual / 2.0
    try:
        return Mesh(solid)
    finally:
        MESH_TOLERANCE_MM = usual


class Mesh:
    """Triangles standing for one solid, with a signed distance to them (negative inside)."""

    def __init__(self, solid: SolidModel) -> None:
        vertices, faces = _sound_triangles(solid)
        mesh = trimesh.Trimesh(vertices, faces, process=True)
        if mesh.volume < 0:
            mesh.invert()
        self.vertices = np.asarray(mesh.vertices, dtype=float)
        self.faces = np.asarray(mesh.faces, dtype=np.int64)
        self.lo, self.hi = self.vertices.min(axis=0), self.vertices.max(axis=0)
        self._distance: vtkImplicitPolyDataDistance | None = None

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Which points are inside, by winding number: the solid angle the whole mesh
        fills as seen from the point, over 4 pi. Near 1 inside and near 0 outside, and
        still so when the mesh has gaps, which is where the signed distance goes wrong."""
        corners = self.vertices[self.faces]
        inside = np.empty(len(points), dtype=bool)
        for start in range(0, len(points), 16):
            a, b, c = (corners[None, :, k] - points[start : start + 16, None] for k in range(3))
            la, lb, lc = (np.linalg.norm(v, axis=2) for v in (a, b, c))
            volume = np.einsum("pti,pti->pt", a, np.cross(b, c))
            below = (
                la * lb * lc
                + np.einsum("pti,pti->pt", a, b) * lc
                + np.einsum("pti,pti->pt", a, c) * lb
                + np.einsum("pti,pti->pt", b, c) * la
            )
            inside[start : start + 16] = np.arctan2(volume, below).sum(axis=1) / (2.0 * np.pi) > 0.5
        return inside

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        if self._distance is None:
            data = vtkPolyData()
            where = vtkPoints()
            where.SetData(numpy_to_vtk(self.vertices, deep=True))
            cells = vtkCellArray()
            offsets = np.arange(0, 3 * len(self.faces) + 1, 3, dtype=np.int64)
            cells.SetData(
                numpy_to_vtkIdTypeArray(offsets, deep=True),
                numpy_to_vtkIdTypeArray(self.faces.ravel(), deep=True),
            )
            data.SetPoints(where)
            data.SetPolys(cells)
            self._distance = vtkImplicitPolyDataDistance()
            self._distance.SetInput(data)
        out = vtkDoubleArray()
        self._distance.FunctionValue(numpy_to_vtk(np.ascontiguousarray(points), deep=True), out)
        return vtk_to_numpy(out).copy()

    def samples_within(self, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Points on this surface inside the box, each with the area it stands for: on
        every triangle, one point for each ``SAMPLE_EDGE_MM`` squared over two of its
        area, and at least one. The points are drawn with a fixed seed, so two runs on
        one file measure the same."""
        corners = self.vertices[self.faces]
        near = np.all((corners.max(axis=1) >= lo) & (corners.min(axis=1) <= hi), axis=1)
        corners = corners[near]
        if not len(corners):
            return np.empty((0, 3)), np.empty(0)
        areas = 0.5 * np.linalg.norm(
            np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
        )
        counts = np.maximum(1, np.ceil(areas / (0.5 * SAMPLE_EDGE_MM**2))).astype(int)
        which = np.repeat(np.arange(len(corners)), counts)
        u, v = np.random.default_rng(0).random((2, len(which)))
        flip = u + v > 1.0
        u, v = np.where(flip, 1.0 - u, u), np.where(flip, 1.0 - v, v)
        single = counts[which] == 1  # a triangle with one point has it at its centre
        u, v = np.where(single, 1.0 / 3.0, u), np.where(single, 1.0 / 3.0, v)
        tri = corners[which]
        points = (
            tri[:, 0] + u[:, None] * (tri[:, 1] - tri[:, 0]) + v[:, None] * (tri[:, 2] - tri[:, 0])
        )
        inside = np.all((points >= lo) & (points <= hi), axis=1)
        self._normals = (
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            / (2.0 * areas[which, None] + 1e-300)
        )[inside]
        return points[inside], (areas / counts)[which][inside]

    def samples_with_normals(
        self, lo: np.ndarray, hi: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """As ``samples_within``, with the outward unit normal at each point."""
        points, areas = self.samples_within(lo, hi)
        return points, areas, (self._normals if len(points) else np.empty((0, 3)))


def entered(a: Mesh, b: Mesh, deeper_than_mm: float) -> tuple[float, float]:
    """How far two solids are into each other: the greatest depth of either surface
    inside the other (mm), and the area of both surfaces that is deeper than the given
    depth (mm^2). That area is the skin of the region the two share.

    A point counts only if the winding number also has it inside. The mesh of a real part is
    not always closed, and the signed distance then calls a few outside points inside:
    8 of 15,254 on one pair of the ODRI biped, up to 3.9 mm "deep"."""
    depth = area = 0.0
    for one, other in ((a, b), (b, a)):
        points, areas = one.samples_within(other.lo, other.hi)
        if not len(points):
            continue
        inside = -other.signed_distance(points)
        flagged = np.flatnonzero(inside > deeper_than_mm)
        if not len(flagged):
            continue
        # The winding number looks at every triangle for every point, so at most
        # CONFIRM_AT_MOST evenly chosen points are put to it and the rest of the area
        # counts in their proportion.
        chosen = flagged[
            np.linspace(0, len(flagged) - 1, min(len(flagged), CONFIRM_AT_MOST)).astype(int)
        ]
        real = other.contains(points[chosen])
        if real.any():
            depth = max(depth, float(inside[chosen[real]].max()))
            area += float(areas[flagged].sum()) * float(
                areas[chosen[real]].sum() / areas[chosen].sum()
            )
    return depth, area


def _layout(parsed: Layout) -> Layout:
    return Layout.model_validate(parsed.model_dump(include=set(Layout.model_fields)))


def _pose_json(pose: Pose) -> JsonValue:
    slide = pose.of(pose.start) - np.asarray(pose.start)
    return {
        "turn_deg": round(float(np.degrees(pose.angle)), 3),
        "slide_mm": [round(float(v), 3) for v in slide],
    }


class PartsUnchangedParams(Layout):
    changed_solids: tuple[int, int]  # fewest and most solids the delivery may hold besides


class PartsUnchanged(Verifier):
    @property
    def name(self) -> str:
        return "parts_unchanged"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = PartsUnchangedParams.model_validate(params)
        self.load_candidate(candidate_step_path)  # an unreadable delivery fails here
        matching = match_fixed(hidden_dir / parsed.fixed, candidate_step_path, _layout(parsed))
        lo, hi = parsed.changed_solids
        count_ok = lo <= len(matching.others) <= hi
        measured: dict[str, JsonValue] = {
            "fixed_solids": len(matching.fixed),
            "delivered_solids": len(matching.candidate),
            "fixed_not_found": list(matching.missing[:50]),
            "other_solids": len(matching.others),
            "moved": {str(i): _pose_json(p) for i, p in matching.poses.items()},
        }
        details = []
        if matching.missing:
            details.append(f"{len(matching.missing)} fixed solid(s) are missing, moved or altered")
        if not count_ok:
            details.append(f"{len(matching.others)} other solid(s); {lo} to {hi} allowed")
        return CheckResult(
            name=self.name,
            passed=not matching.missing and count_ok,
            measured=measured,
            expected={
                "changed_solids": [lo, hi],
                "length_tolerance_mm": parsed.length_tolerance_mm,
            },
            details="; ".join(details),
        )


class Allowance(BaseModel):
    """Fixed solid ``fixed_index`` and ``other_index`` (left out: any changed solid) may
    be into each other this deep, over this area."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fixed_index: int = Field(ge=0)
    other_index: int | None = Field(default=None, ge=0)
    max_depth_mm: float = Field(gt=0.0)
    max_area_mm2: float = Field(gt=0.0)
    # The volume the two share in the original, with a tenth to spare (exact shapes). The depth is the greatest reading over the samples of a
    # mesh, and on a thread drawn solid it moved from 0.25 to 0.43 mm on rigid copies of one screw (17 Nov 2026: three false failures). Where
    # this is given, a pair that reads deeper than its allowance fails only if it also shares more volume than the original's.
    max_volume_mm3: float | None = Field(default=None, gt=0.0)


class NoNewOverlapParams(Layout):
    allowed: tuple[Allowance, ...] = ()
    max_depth_mm: float = Field(
        default=0.03, gt=MESH_TOLERANCE_MM
    )  # shallower than this is touching
    max_area_mm2: float = Field(default=0.2, ge=0.0)  # area deeper than that, with no allowance


class _Meshes:
    """Meshes of delivered solids, made when first asked for."""

    def __init__(self, solids: list[SolidModel]) -> None:
        self._solids = solids
        self._made: dict[int, Mesh] = {}

    def __getitem__(self, index: int) -> Mesh:
        if index not in self._made:
            self._made[index] = Mesh(self._solids[index])
        return self._made[index]


class NoNewOverlap(Verifier):
    @property
    def name(self) -> str:
        return "no_new_overlap"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = NoNewOverlapParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        matching = match_fixed(hidden_dir / parsed.fixed, candidate_step_path, _layout(parsed))
        candidate = matching.candidate
        allowed = {
            frozenset((a.fixed_index, -1 if a.other_index is None else a.other_index)): a
            for a in parsed.allowed
        }
        # Each delivered solid under the name the allowances use: its fixed index, or -1.
        names = dict.fromkeys(matching.others, -1) | {j: i for i, j in matching.found.items()}
        stays = {j for i, j in matching.found.items() if i not in matching.poses}
        active = [j for j in names if j not in stays]  # changed and moved solids
        meshes = _Meshes(candidate)
        overlaps: list[JsonValue] = []
        pairs = 0
        for n, j in enumerate(active):
            part = candidate[j]
            for k in [*sorted(stays), *active[n + 1 :]]:
                if not part.boxes_overlap(candidate[k], margin=0.1):
                    continue
                depth, area = entered(meshes[j], meshes[k], parsed.max_depth_mm)
                pairs += 1
                allowance = (
                    None
                    if names[j] == names[k] == -1
                    else allowed.get(frozenset((names[j], names[k])))
                )
                depth_limit = allowance.max_depth_mm if allowance else float("inf")
                area_limit = allowance.max_area_mm2 if allowance else parsed.max_area_mm2
                worse = area > area_limit or (area > parsed.max_area_mm2 and depth > depth_limit)
                # A pair that shares volume in the original (a thread or a fit drawn solid) is judged on the exact volume it shares now. The
                # mesh readings only raise the question: on an exact copy of a countersunk seat they have read 1.13 mm2 against 1.0, and a
                # thread engaged over more length than our reference read as a larger skin.
                if worse and allowance is not None and allowance.max_volume_mm3 is not None:
                    worse = (
                        float(candidate[j].shape.intersect(candidate[k].shape).Volume())
                        > allowance.max_volume_mm3
                    )
                if worse:
                    overlaps.append(
                        {
                            "delivered": [j, k],
                            "fixed": [names[j], names[k]],
                            "depth_mm": round(depth, 4),
                            "area_mm2": round(area, 3),
                            "allowed_area_mm2": area_limit,
                        }
                    )
        return CheckResult(
            name=self.name,
            passed=not overlaps,
            measured={
                "changed_solids": len(matching.others),
                "moved_solids": len(matching.poses),
                "pairs_tested": pairs,
                "overlaps": overlaps[:30],
            },
            expected={
                "max_depth_mm": parsed.max_depth_mm,
                "max_area_mm2": parsed.max_area_mm2,
                "allowances": len(allowed),
            },
            details=f"{len(overlaps)} overlap(s) beyond what the original has",
        )


class Target(BaseModel):
    """Where solid ``a`` must carry the point ``at``: inside the box ``lo`` to ``hi``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    a: int = Field(ge=0)
    at: tuple[float, float]
    lo: tuple[float, float]
    hi: tuple[float, float]


class JointsHoldParams(Layout):
    targets: tuple[Target, ...] = ()
    joint_tolerance_mm: float = Field(default=0.05, gt=0.0)


class JointsHold(Verifier):
    """Every joint's point is carried to one place by both its solids, and every target
    point lands in its box."""

    @property
    def name(self) -> str:
        return "joints_hold"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = JointsHoldParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        matching = match_fixed(hidden_dir / parsed.fixed, candidate_step_path, _layout(parsed))
        apart: list[JsonValue] = []
        worst = 0.0
        for joint in parsed.joints:
            if joint.a in matching.missing or joint.b in matching.missing:
                apart.append({"a": joint.a, "b": joint.b, "apart_mm": None})
                continue
            gap = carried_apart(matching.pose(joint.a), matching.pose(joint.b), joint.at)
            worst = max(worst, gap)
            if gap > parsed.joint_tolerance_mm:
                apart.append({"a": joint.a, "b": joint.b, "apart_mm": round(gap, 4)})
        missed: list[JsonValue] = []
        for target in parsed.targets:
            y, z = matching.pose(target.a).of(target.at)
            if target.a in matching.missing or not (
                target.lo[0] <= y <= target.hi[0] and target.lo[1] <= z <= target.hi[1]
            ):
                missed.append({"a": target.a, "at": [round(float(y), 3), round(float(z), 3)]})
        return CheckResult(
            name=self.name,
            passed=not apart and not missed,
            measured={
                "joints": len(parsed.joints),
                "worst_apart_mm": round(worst, 4),
                "apart": apart[:30],
                "targets_missed": missed,
            },
            expected={
                "joint_tolerance_mm": parsed.joint_tolerance_mm,
                "targets": len(parsed.targets),
            },
            details=f"{len(apart)} joint(s) apart, {len(missed)} target(s) missed",
        )


def contact_area(part: Mesh, body: Mesh, within_mm: float, backing_mm: float) -> float:
    """Area of ``part``'s surface that rests on ``body``: within ``within_mm`` of its
    surface, with ``body``'s material ``backing_mm`` further on (so a foil does not count)."""
    points, areas, normals = part.samples_with_normals(body.lo - within_mm, body.hi + within_mm)
    if not len(points):
        return 0.0
    near = np.flatnonzero(np.abs(body.signed_distance(points)) <= within_mm)
    if not len(near):
        return 0.0
    chosen = near[np.linspace(0, len(near) - 1, min(len(near), CONFIRM_AT_MOST)).astype(int)]
    backed = body.contains(points[chosen] + backing_mm * normals[chosen])
    return float(areas[near].sum()) * float(areas[chosen[backed]].sum() / areas[chosen].sum())


class Seat(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    fixed_index: int = Field(ge=0)
    area_mm2: float = Field(gt=0.0)  # what rests on the changed part in the original


class StillSeatedParams(Layout):
    seats: tuple[Seat, ...]
    keep_fraction: float = Field(default=0.9, gt=0.0, le=1.0)
    within_mm: float = Field(default=0.03, gt=0.0)
    backing_mm: float = Field(default=0.5, gt=0.0)


class StillSeated(Verifier):
    """Every listed fixed solid rests on the changed solids over at least the stated
    share of the area it rested on in the original."""

    @property
    def name(self) -> str:
        return "still_seated"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = StillSeatedParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        matching = match_fixed(hidden_dir / parsed.fixed, candidate_step_path, _layout(parsed))
        meshes = _Meshes(matching.candidate)
        loose: list[JsonValue] = []
        least = 1.0
        for seat in parsed.seats:
            j = matching.found.get(seat.fixed_index)
            area = (
                0.0
                if j is None
                else sum(
                    contact_area(meshes[j], meshes[k], parsed.within_mm, parsed.backing_mm)
                    for k in matching.others
                )
            )
            if j is not None and area < parsed.keep_fraction * seat.area_mm2:
                # Read again on a mesh twice as fine before calling a part loose. An exact copy of a seat, turned 4.5 degrees with its
                # part, read 37.4 mm2 at the usual mesh and 42.6 at the finer one, against 42.5 in the original.
                area = max(
                    area,
                    sum(
                        contact_area(
                            _finer(matching.candidate[j]),
                            _finer(matching.candidate[k]),
                            parsed.within_mm,
                            parsed.backing_mm,
                        )
                        for k in matching.others
                    ),
                )
            least = min(least, area / seat.area_mm2)
            if area < parsed.keep_fraction * seat.area_mm2:
                loose.append(
                    {
                        "fixed": seat.fixed_index,
                        "area_mm2": round(area, 2),
                        "original_mm2": seat.area_mm2,
                    }
                )
        return CheckResult(
            name=self.name,
            passed=not loose,
            measured={
                "seats": len(parsed.seats),
                "least_share": round(least, 3),
                "loose": loose[:30],
            },
            expected={"keep_fraction": parsed.keep_fraction},
            details=f"{len(loose)} part(s) no longer seated",
        )


def clearance(part: Mesh, body: Mesh, reach_mm: float) -> float:
    """Least distance from ``part``'s surface to ``body``'s, or ``reach_mm`` if further."""
    points, _ = part.samples_within(body.lo - reach_mm, body.hi + reach_mm)
    return (
        min(reach_mm, float(np.abs(body.signed_distance(points)).min()))
        if len(points)
        else reach_mm
    )


class Running(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    fixed_index: int = Field(ge=0)
    min_gap_mm: float = Field(gt=0.0)


class RunningClearanceParams(Layout):
    running: tuple[Running, ...]


class RunningClearance(Verifier):
    """Every listed turning part keeps its stated gap to the changed solids."""

    @property
    def name(self) -> str:
        return "running_clearance"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = RunningClearanceParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        matching = match_fixed(hidden_dir / parsed.fixed, candidate_step_path, _layout(parsed))
        meshes = _Meshes(matching.candidate)
        rubbing: list[JsonValue] = []
        for part in parsed.running:
            j = matching.found.get(part.fixed_index)
            gap = (
                0.0
                if j is None
                else min(
                    (
                        clearance(meshes[j], meshes[k], 2.0 * part.min_gap_mm)
                        for k in matching.others
                    ),
                    default=0.0,
                )
            )
            if gap < part.min_gap_mm - GAP_READING_MM:
                rubbing.append(
                    {
                        "fixed": part.fixed_index,
                        "gap_mm": round(gap, 3),
                        "min_gap_mm": part.min_gap_mm,
                    }
                )
        return CheckResult(
            name=self.name,
            passed=not rubbing,
            measured={"running_parts": len(parsed.running), "too_close": rubbing[:30]},
            expected={},
            details=f"{len(rubbing)} turning part(s) too close to the changed part",
        )


class ReworkIsLocalParams(Layout):
    original: FileName  # the changed part as the original has it
    reach_mm: float = Field(
        gt=0.0
    )  # how far from a moved solid, old place or new, the part may differ
    volume_ratio: tuple[float, float]  # least and most of the original's volume
    surface_tolerance_mm: float = Field(default=0.03, gt=0.0)
    max_off_area_mm2: float = Field(default=1.0, ge=0.0)
    also_near: list[int] = Field(
        default_factory=list
    )  # fixed solids that stay where they are and round which the part may differ too (a rod it must let through)


class ReworkIsLocal(Verifier):
    """The changed part is one valid solid, inside the original's box, with volume in the
    stated range, and its surface is the original's everywhere further than ``reach_mm``
    from a moved solid's old or new place."""

    @property
    def name(self) -> str:
        return "rework_is_local"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = ReworkIsLocalParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        matching = match_fixed(hidden_dir / parsed.fixed, candidate_step_path, _layout(parsed))
        original = SolidModel.from_step(hidden_dir / parsed.original)
        if len(matching.others) != 1:
            return CheckResult(
                name=self.name,
                passed=False,
                measured={"other_solids": len(matching.others)},
                expected={"other_solids": 1},
                details="the delivery must hold exactly one changed solid",
            )
        changed = matching.candidate[matching.others[0]]
        # Soundness is judged on the solid as read: a mesh made on it by an earlier check
        # can make the same solid read as unsound.
        BRepTools.Clean_s(changed.shape.wrapped)
        sound = changed.is_valid
        ratio = changed.volume / original.volume
        box, limit = changed.bounding_box, original.bounding_box
        inside_box = box.within(limit, 0.1)
        before, after = Mesh(original), Mesh(changed)
        everything = (np.minimum(before.lo, after.lo) - 1.0, np.maximum(before.hi, after.hi) + 1.0)
        # The moved solids are sampled out to ``reach_mm`` beyond the shell's box: a motor that stands out of the shell is near the shell's
        # edge by its part outside the box too (clipped to the box, shell 5 to 8 mm from the motor read as further than 12).
        reachable = (everything[0] - parsed.reach_mm, everything[1] + parsed.reach_mm)
        clouds = []
        for index in matching.poses:
            for solid in (matching.fixed[index], matching.candidate[matching.found[index]]):
                clouds.append(Mesh(solid).samples_within(*reachable)[0][::2])
        for index in parsed.also_near:
            clouds.append(Mesh(matching.fixed[index]).samples_within(*reachable)[0][::2])
        off = 0.0
        near_moved = KDTree(np.vstack(clouds)) if clouds else None
        for one, other in ((before, after), (after, before)):
            points, areas = one.samples_within(*everything)
            away = np.ones(len(points), dtype=bool)
            if near_moved is not None:
                away = (
                    near_moved.query(points, distance_upper_bound=parsed.reach_mm)[0]
                    > parsed.reach_mm
                )
            differs = np.abs(other.signed_distance(points[away])) > parsed.surface_tolerance_mm
            off += float(areas[away][differs].sum())
        passed = (
            sound
            and changed.solid_count == 1
            and inside_box
            and parsed.volume_ratio[0] <= ratio <= parsed.volume_ratio[1]
            and off <= parsed.max_off_area_mm2
        )
        return CheckResult(
            name=self.name,
            passed=passed,
            measured={
                "valid": sound,
                "inside_original_box": inside_box,
                "volume_ratio": round(ratio, 4),
                "area_changed_away_from_moves_mm2": round(off, 2),
            },
            expected={
                "volume_ratio": list(parsed.volume_ratio),
                "reach_mm": parsed.reach_mm,
                "max_off_area_mm2": parsed.max_off_area_mm2,
            },
            details=""
            if passed
            else "the changed part differs from the original where it may not, or is not one sound solid of the right size",
        )


def _ray_tree(meshes: list[Mesh]) -> vtkOBBTree:
    vertices = np.vstack([m.vertices for m in meshes])
    starts = np.cumsum([0, *(len(m.vertices) for m in meshes[:-1])])
    faces = np.vstack([m.faces + start for m, start in zip(meshes, starts, strict=True)])
    data = vtkPolyData()
    where = vtkPoints()
    where.SetData(numpy_to_vtk(vertices, deep=True))
    cells = vtkCellArray()
    offsets = np.arange(0, 3 * len(faces) + 1, 3, dtype=np.int64)
    cells.SetData(
        numpy_to_vtkIdTypeArray(offsets, deep=True),
        numpy_to_vtkIdTypeArray(np.ascontiguousarray(faces).ravel(), deep=True),
    )
    data.SetPoints(where)
    data.SetPolys(cells)
    tree = vtkOBBTree()
    tree.SetDataSet(data)
    tree.BuildLocator()
    tree._kept = data  # the tree does not keep its data alive
    return tree


def escape_share(
    watched: list[Mesh], cover: list[Mesh], parts: list[Mesh], rays: int, wall_mm: float
) -> float:
    """The share of straight lines from the watched parts' surfaces that get out. A line
    is stopped by any part, or by ``wall_mm`` or more of the cover along its way (so a
    foil does not count). Start points and directions are drawn with a fixed seed."""
    sampled = [m.samples_within(m.lo - 1.0, m.hi + 1.0) for m in watched]
    points, areas = np.vstack([p for p, _ in sampled]), np.concatenate([a for _, a in sampled])
    rng = np.random.default_rng(0)
    starts = points[rng.choice(len(points), rays, p=areas / areas.sum())]
    along = rng.normal(size=(rays, 3))
    along /= np.linalg.norm(along, axis=1)[:, None]
    solid, skin = _ray_tree(parts), _ray_tree(cover)
    hits, cells = vtkPoints(), vtkIdList()
    out = 0
    for start, way in zip(starts, along, strict=True):
        a, b = start + 1e-3 * way, start + 600.0 * way
        if solid.IntersectWithLine(a, b, hits, cells):
            continue
        skin.IntersectWithLine(a, b, hits, cells)
        n = hits.GetNumberOfPoints()
        at = np.sort((vtk_to_numpy(hits.GetData()) - a) @ way) if n else np.empty(0)
        through = float((at[1::2] - at[0 : 2 * (n // 2) : 2]).sum())
        out += through < wall_mm
    return out / rays


class StaysEnclosedParams(Layout):
    watch: tuple[int, ...]  # fixed indices of the parts that must stay covered
    max_escape_share: float = Field(ge=0.0, le=1.0)
    rays: int = Field(default=20000, gt=0)
    wall_mm: float = Field(default=1.0, gt=0.0)


class StaysEnclosed(Verifier):
    """The changed part still covers the listed parts: of the straight lines leaving
    their surfaces, no larger share gets out than stated."""

    @property
    def name(self) -> str:
        return "stays_enclosed"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = StaysEnclosedParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        matching = match_fixed(hidden_dir / parsed.fixed, candidate_step_path, _layout(parsed))
        meshes = _Meshes(matching.candidate)
        lost = [i for i in parsed.watch if i not in matching.found]
        share = 1.0
        if not lost and matching.others:
            others = set(matching.others)
            share = escape_share(
                [meshes[matching.found[i]] for i in parsed.watch],
                [meshes[k] for k in matching.others],
                [meshes[k] for k in range(len(matching.candidate)) if k not in others],
                parsed.rays,
                parsed.wall_mm,
            )
        return CheckResult(
            name=self.name,
            passed=share <= parsed.max_escape_share,
            measured={"escape_share": round(share, 4), "watched_not_found": lost},
            expected={
                "max_escape_share": parsed.max_escape_share,
                "wall_mm": parsed.wall_mm,
                "rays": parsed.rays,
            },
            details=f"{share:.4f} of the lines from the covered parts get out",
        )


def screw_head(screw: cq.Shape) -> tuple[float, float, float, int]:
    """A screw lying along X: (y, z) of its axis, x of the outer face of its head, and the
    way a driver comes onto it (+1: from +x, -1: from -x). The head is the wider end."""
    box = screw.BoundingBox()
    y, z = (box.ymin + box.ymax) / 2, (box.zmin + box.zmax) / 2
    width = []
    for x in (box.xmin + 0.3, box.xmax - 0.3):
        slab = screw.intersect(
            cq.Solid.makeBox(
                0.2, box.ylen + 2, box.zlen + 2, cq.Vector(x - 0.1, box.ymin - 1, box.zmin - 1)
            )
        )
        width.append(slab.BoundingBox().ylen if slab.Volume() > 1e-9 else 0.0)
    return (y, z, box.xmin, -1) if width[0] > width[1] else (y, z, box.xmax, +1)


def driver_run(
    screw: cq.Shape, others: list[cq.Shape], tool_radius_mm: float, reach_mm: float
) -> tuple[float, int]:
    """How far a straight driver of the given radius can stand off the screw's head along
    its axis before it meets another solid (mm, at most ``reach_mm``), and which solid
    (index into ``others``, -1 for none). Exact shapes, no mesh."""
    y, z, x, way = screw_head(screw)
    tool = cq.Solid.makeCylinder(
        tool_radius_mm, reach_mm, cq.Vector(x + way * 0.02, y, z), cq.Vector(way, 0, 0)
    )
    lo, hi = (x, x + reach_mm) if way > 0 else (x - reach_mm, x)
    run, first = reach_mm, -1
    for k, other in enumerate(others):
        box = other.BoundingBox()
        if (
            box.ymin > y + tool_radius_mm
            or box.ymax < y - tool_radius_mm
            or box.zmin > z + tool_radius_mm
            or box.zmax < z - tool_radius_mm
            or box.xmin > hi
            or box.xmax < lo
        ):
            continue
        dist = BRepExtrema_DistShapeShape(tool.wrapped, other.wrapped)
        if not dist.IsDone() or dist.Value() > 1e-6:
            continue
        # The two meet. Where, along the axis: the nearest point of the other solid inside the tool, found by shortening the tool.
        near, far = 0.0, reach_mm
        for _ in range(12):  # to 60 / 4096 mm
            mid = (near + far) / 2
            part = cq.Solid.makeCylinder(
                tool_radius_mm, mid, cq.Vector(x + way * 0.02, y, z), cq.Vector(way, 0, 0)
            )
            probe = BRepExtrema_DistShapeShape(part.wrapped, other.wrapped)
            if probe.IsDone() and probe.Value() <= 1e-6:
                far = mid
            else:
                near = mid
        if near < run:
            run, first = near, k
    return run, first


class Screw(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    fixed_index: int
    tool_radius_mm: float = Field(gt=0.0)  # the driver, across its corners
    free_run_mm: float = Field(
        ge=0.0
    )  # what stands free in front of the head in the original with the later parts away, capped at the driver's length
    fitted_later: tuple[
        int, ...
    ] = ()  # fixed solids that stand in front of the head in the original: they go on after the screw is driven


class FastenersDrivableParams(Layout):
    screws: tuple[Screw, ...]
    reach_mm: float = Field(
        default=25.0, gt=0.0
    )  # a driver's length: free run beyond this is not asked
    # The share of the original's run that must stay free. Not a length: 0.5 mm of slack failed our own proof, where a bearing boss copied to
    # its new place stands 0.8 mm into a 10 mm run; what the check is for is a head that is covered or a path that is shut.
    keep_fraction: float = Field(default=0.8, gt=0.0, le=1.0)


class FastenersDrivable(Verifier):
    """Every listed screw can still be reached by its driver: straight along its axis onto
    the head, with at least ``keep_fraction`` of the free run the original has. The parts
    that stand in front of a head in the original are fitted after the screw is driven,
    so they are taken away first: the run is to the changed part or to anything else.
    A head sunk into a wall, a boss in front of it, or a wall put behind the part that
    covers it, fails. Screws with little room in the original are not listed."""

    @property
    def name(self) -> str:
        return "fasteners_drivable"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = FastenersDrivableParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        matching = match_fixed(hidden_dir / parsed.fixed, candidate_step_path, _layout(parsed))
        shapes = [model.shape for model in matching.candidate]
        blocked: list[JsonValue] = []
        least = None
        for screw in parsed.screws:
            j = matching.found.get(screw.fixed_index)
            if j is None:
                blocked.append({"fixed": screw.fixed_index, "missing": True})
                continue
            need = min(screw.free_run_mm, parsed.reach_mm) * parsed.keep_fraction
            away = {j, *(matching.found[i] for i in screw.fitted_later if i in matching.found)}
            kept = [k for k in range(len(shapes)) if k not in away]
            run, first = driver_run(
                shapes[j], [shapes[k] for k in kept], screw.tool_radius_mm, parsed.reach_mm
            )
            least = run - need if least is None else min(least, run - need)
            if run < need:
                blocked.append(
                    {
                        "fixed": screw.fixed_index,
                        "free_run_mm": round(run, 2),
                        "needed_mm": round(need, 2),
                        "met": kept[first],
                    }
                )
        return CheckResult(
            name=self.name,
            passed=not blocked,
            measured={
                "screws": len(parsed.screws),
                "blocked": blocked[:30],
                "least_room_mm": None if least is None else round(least, 2),
            },
            expected={"reach_mm": parsed.reach_mm, "keep_fraction": parsed.keep_fraction},
            details=f"{len(blocked)} screw(s) a driver can no longer reach as in the original",
        )


class Thread(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    fixed_index: int
    area_mm2: float = Field(
        gt=0.0
    )  # of the screw's surface that lies inside the changed part in the original (the thread drawn solid)


class ThreadsHoldParams(Layout):
    threads: tuple[Thread, ...]
    keep_fraction: float = Field(default=0.8, gt=0.0, le=1.0)
    depth_mm: float = Field(default=0.03, gt=0.0)


def thread_area(screw: Mesh, body: Mesh, depth_mm: float) -> float:
    """Area of the screw's own surface lying deeper than ``depth_mm`` inside the body."""
    points, areas = screw.samples_within(body.lo, body.hi)
    if not len(points):
        return 0.0
    inside = -body.signed_distance(points) > depth_mm
    if not inside.any():
        return 0.0
    return float(areas[inside][body.contains(points[inside])].sum())


class ThreadsHold(Verifier):
    """Every listed screw is still screwed into the changed part: as much of its thread
    lies in that part's material as in the original, less a stated share. A screw left
    standing in a clearance hole fails; ``no_new_overlap`` only says it may not go deeper."""

    @property
    def name(self) -> str:
        return "threads_hold"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = ThreadsHoldParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        matching = match_fixed(hidden_dir / parsed.fixed, candidate_step_path, _layout(parsed))
        meshes = _Meshes(matching.candidate)
        loose: list[JsonValue] = []
        least = 1.0
        for thread in parsed.threads:
            j = matching.found.get(thread.fixed_index)
            area = (
                0.0
                if j is None
                else max(
                    (thread_area(meshes[j], meshes[k], parsed.depth_mm) for k in matching.others),
                    default=0.0,
                )
            )
            least = min(least, area / thread.area_mm2)
            if area < parsed.keep_fraction * thread.area_mm2:
                loose.append(
                    {
                        "fixed": thread.fixed_index,
                        "area_mm2": round(area, 2),
                        "original_mm2": thread.area_mm2,
                    }
                )
        return CheckResult(
            name=self.name,
            passed=not loose,
            measured={
                "threads": len(parsed.threads),
                "least_share": round(least, 3),
                "loose": loose[:30],
            },
            expected={"keep_fraction": parsed.keep_fraction},
            details=f"{len(loose)} screw(s) no longer screwed into the changed part",
        )


class Near(BaseModel):
    """Solid ``a`` carries the point ``at_a`` and solid ``b`` the point ``at_b`` (both (y, z) in the
    original; use a point each solid keeps under its own symmetry, such as its axis or its
    centre). In the delivery the two must lie no further apart than ``max_mm``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    a: int = Field(ge=0)
    at_a: tuple[float, float]
    b: int = Field(ge=0)
    at_b: tuple[float, float]
    max_mm: float = Field(gt=0.0)


class Route(BaseModel):
    """Equal parts set along a run (clips along a cable): one of them within ``first_mm`` of where the run starts, each further one
    within ``step_mm`` of the one before, the last within ``last_mm`` of where the run ends. Which part is which does not matter."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    parts: tuple[int, ...] = Field(min_length=1)
    at: tuple[
        tuple[float, float], ...
    ]  # a point of each part in the original, in the order of ``parts``
    start: int = Field(ge=0)
    at_start: tuple[float, float]
    end: int = Field(ge=0)
    at_end: tuple[float, float]
    first_mm: float = Field(gt=0.0)
    step_mm: float = Field(gt=0.0)
    last_mm: float = Field(gt=0.0)


class StaysNearParams(Layout):
    near: tuple[Near, ...] = ()
    routes: tuple[Route, ...] = ()


class StaysNear(Verifier):
    """A part that has to sit near another (a cable clip near the motor it serves) does."""

    @property
    def name(self) -> str:
        return "stays_near"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = StaysNearParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        matching = match_fixed(hidden_dir / parsed.fixed, candidate_step_path, _layout(parsed))
        far: list[JsonValue] = []
        for item in parsed.near:
            if item.a in matching.missing or item.b in matching.missing:
                far.append({"a": item.a, "b": item.b, "apart_mm": None})
                continue
            apart = float(
                np.linalg.norm(
                    matching.pose(item.a).of(item.at_a) - matching.pose(item.b).of(item.at_b)
                )
            )
            if apart > item.max_mm:
                far.append(
                    {"a": item.a, "b": item.b, "apart_mm": round(apart, 3), "max_mm": item.max_mm}
                )
        for route in parsed.routes:
            ends = (route.start, route.end, *route.parts)
            if any(i in matching.missing for i in ends):
                far.append({"route": list(route.parts), "apart_mm": None})
                continue
            start, end = (
                matching.pose(route.start).of(route.at_start),
                matching.pose(route.end).of(route.at_end),
            )
            points = [matching.pose(i).of(at) for i, at in zip(route.parts, route.at, strict=True)]
            best: tuple[float, list[float]] | None = None
            for order in itertools.permutations(range(len(points))):
                legs = [
                    float(np.linalg.norm(points[order[0]] - start)),
                    *(
                        float(np.linalg.norm(points[b] - points[a]))
                        for a, b in itertools.pairwise(order)
                    ),
                    float(np.linalg.norm(points[order[-1]] - end)),
                ]
                limits = [route.first_mm, *([route.step_mm] * (len(points) - 1)), route.last_mm]
                over = max(leg - limit for leg, limit in zip(legs, limits, strict=True))
                if best is None or over < best[0]:
                    best = (over, legs)
            if best is not None and best[0] > 0.0:
                far.append(
                    {
                        "route": list(route.parts),
                        "legs_mm": [round(leg, 3) for leg in best[1]],
                        "max_mm": [route.first_mm, route.step_mm, route.last_mm],
                    }
                )
        return CheckResult(
            name=self.name,
            passed=not far,
            measured={"pairs": len(parsed.near), "routes": len(parsed.routes), "too_far": far},
            expected={},
            details=f"{len(far)} part(s) further from where they belong than allowed",
        )


def thin_wall_area(
    solid: Mesh, min_wall_mm: float, beside: Sequence[Mesh] = (), beside_mm: float = 0.0
) -> float:
    """Area of the solid's surface behind which there is less than ``min_wall_mm`` of
    material: from each surface sample a line goes straight in (against the normal), and
    the sample counts if the line leaves the solid again within that length. Both faces
    of a thin wall count, so a wall of area A reads about 2 A."""
    points, areas, normals = solid.samples_with_normals(solid.lo - 1.0, solid.hi + 1.0)
    tree = _ray_tree([solid])
    hits, cells = vtkPoints(), vtkIdList()
    thin = 0.0
    counted = np.ones(len(points), dtype=bool)
    for other in beside:  # surface next to a screw is the edge of its countersink or of its tapped hole, which is not a wall
        near = np.all((points > other.lo - beside_mm) & (points < other.hi + beside_mm), axis=1)
        if near.any():
            counted[
                np.flatnonzero(near)[np.abs(other.signed_distance(points[near])) < beside_mm]
            ] = False
    for point, area, normal, count in zip(points, areas, normals, counted, strict=True):
        if count and tree.IntersectWithLine(
            point - 0.02 * normal, point - min_wall_mm * normal, hits, cells
        ):
            thin += float(area)
    return thin


class WallsHoldParams(Layout):
    original: FileName  # the changed part as the original has it
    min_wall_mm: float = Field(gt=0.0)
    thin_area_mm2: float = Field(
        ge=0.0
    )  # surface of the original with less than ``min_wall_mm`` behind it (its own thin features)
    max_added_mm2: float = Field(ge=0.0)  # how much more of it the delivery may have
    # Screws whose countersinks and tapped holes are in the changed part. Surface within ``beside_screws_mm`` of one is left out, in the
    # delivery and in the original alike (the original's figure is then measured here and ``thin_area_mm2`` is not used). Added 18 Nov:
    # three sound parts with four M4 countersinks read 100 to 150 mm2 of "thin wall" that was only the countersinks' feather edges.
    screws: tuple[int, ...] = ()
    beside_screws_mm: float = Field(default=0.75, gt=0.0)


class WallsHold(Verifier):
    """The changed part has no thin wall that the original does not have. Thin features
    of the original (a mounting ring, a lug) may be copied to a new place: what is
    compared is how much surface in all has less than ``min_wall_mm`` of material behind
    it. A wall cut down to a foil to make room adds to it; so does a feather edge."""

    @property
    def name(self) -> str:
        return "walls_hold"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = WallsHoldParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        matching = match_fixed(hidden_dir / parsed.fixed, candidate_step_path, _layout(parsed))
        if len(matching.others) != 1:
            return CheckResult(
                name=self.name,
                passed=False,
                measured={"other_solids": len(matching.others)},
                expected={"other_solids": 1},
                details="the delivery must hold exactly one changed solid",
            )
        today = parsed.thin_area_mm2
        if parsed.screws:
            now = [
                Mesh(matching.candidate[matching.found[i]])
                for i in parsed.screws
                if i in matching.found
            ]
            thin = thin_wall_area(
                Mesh(matching.candidate[matching.others[0]]),
                parsed.min_wall_mm,
                now,
                parsed.beside_screws_mm,
            )
            before = [Mesh(matching.fixed[i]) for i in parsed.screws]
            today = thin_wall_area(
                Mesh(SolidModel.from_step(hidden_dir / parsed.original)),
                parsed.min_wall_mm,
                before,
                parsed.beside_screws_mm,
            )
        else:
            thin = thin_wall_area(Mesh(matching.candidate[matching.others[0]]), parsed.min_wall_mm)
        added = thin - today
        return CheckResult(
            name=self.name,
            passed=added <= parsed.max_added_mm2,
            measured={
                "thin_area_mm2": round(thin, 1),
                "original_mm2": round(today, 1),
                "added_mm2": round(added, 1),
            },
            expected={"min_wall_mm": parsed.min_wall_mm, "max_added_mm2": parsed.max_added_mm2},
            details=""
            if added <= parsed.max_added_mm2
            else "the changed part has thin wall that the original does not have",
        )


def unreached_along_x(solid: Mesh, split_x: float, off_mm: float = 0.03) -> float:
    """Area of the solid's surface that no straight line along x reaches, the solid taken as two halves that meet at the plane
    x = ``split_x``. A point of the half below the plane is reached if nothing of the solid lies between it and the plane going +x,
    or between it and the outside going -x; a point of the other half likewise, mirrored. Lines start ``off_mm`` off the surface, so a
    wall that stands square to the plane (no draft) counts as reached."""
    points, areas, normals = solid.samples_with_normals(solid.lo - 1.0, solid.hi + 1.0)
    tree = _ray_tree([solid])
    hits, cells = vtkPoints(), vtkIdList()
    lo, hi = float(solid.lo[0]) - 1.0, float(solid.hi[0]) + 1.0
    area = 0.0
    for point, size, normal in zip(points, areas, normals, strict=True):
        start = point + off_mm * normal
        below = start[0] < split_x
        # The line stops just short of the plane: a face lying in the plane belongs to the other half (its mating face).
        to_split = np.array([split_x - 0.01 if below else split_x + 0.01, start[1], start[2]])
        to_outside = np.array([lo if below else hi, start[1], start[2]])
        if (
            abs(start[0] - split_x) > 0.02
            and tree.IntersectWithLine(start, to_split, hits, cells)
            and tree.IntersectWithLine(start, to_outside, hits, cells)
        ):
            area += float(size)
    return area


class ReleasesAlongXParams(Layout):
    original: FileName  # the changed part as the original has it
    split_x: float  # where the part's two halves meet
    max_added_mm2: float = Field(
        ge=0.0
    )  # how much more unreached surface than the original the delivery may have


class ReleasesAlongX(Verifier):
    """The changed part can still be made as two halves, each in a tool that opens along x with no side action: it has no more surface
    that a straight line along x cannot reach than the original has (the original's own such places stay)."""

    @property
    def name(self) -> str:
        return "releases_along_x"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = ReleasesAlongXParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        matching = match_fixed(hidden_dir / parsed.fixed, candidate_step_path, _layout(parsed))
        if len(matching.others) != 1:
            return CheckResult(
                name=self.name,
                passed=False,
                measured={"other_solids": len(matching.others)},
                expected={"other_solids": 1},
                details="the delivery must hold exactly one changed solid",
            )
        now = unreached_along_x(Mesh(matching.candidate[matching.others[0]]), parsed.split_x)
        today = unreached_along_x(
            Mesh(SolidModel.from_step(hidden_dir / parsed.original)), parsed.split_x
        )
        added = now - today
        return CheckResult(
            name=self.name,
            passed=added <= parsed.max_added_mm2,
            measured={
                "unreached_mm2": round(now, 1),
                "original_mm2": round(today, 1),
                "added_mm2": round(added, 1),
            },
            expected={"split_x": parsed.split_x, "max_added_mm2": parsed.max_added_mm2},
            details=""
            if added <= parsed.max_added_mm2
            else "the changed part has surface that a tool opening along x cannot form, which the original does not have",
        )


def narrow_slot_area(solid: Mesh, gap_mm: float, off_mm: float = 0.02) -> float:
    """Area of the solid's surface that faces the solid's own surface again across less than ``gap_mm`` of air: a straight line from the
    point along its outward normal meets the surface within that distance. In a mould such a gap is a wall of tool steel that thin."""
    points, areas, normals = solid.samples_with_normals(solid.lo - 1.0, solid.hi + 1.0)
    tree = _ray_tree([solid])
    hits, cells = vtkPoints(), vtkIdList()
    area = 0.0
    for point, size, normal in zip(points, areas, normals, strict=True):
        if tree.IntersectWithLine(point + off_mm * normal, point + gap_mm * normal, hits, cells):
            area += float(size)
    return area


class NoNarrowSlotsParams(Layout):
    original: FileName  # the changed part as the original has it
    gap_mm: float = Field(gt=0.0)  # a slot narrower than this counts
    max_added_mm2: float = Field(
        ge=0.0
    )  # how much more such surface than the original the delivery may have


class NoNarrowSlots(Verifier):
    """The changed part has no more surface facing itself across a gap narrower than ``gap_mm`` than the original has: the tool that
    forms it would need steel that thin there (the original's own such places stay)."""

    @property
    def name(self) -> str:
        return "no_narrow_slots"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = NoNarrowSlotsParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        matching = match_fixed(hidden_dir / parsed.fixed, candidate_step_path, _layout(parsed))
        if len(matching.others) != 1:
            return CheckResult(
                name=self.name,
                passed=False,
                measured={"other_solids": len(matching.others)},
                expected={"other_solids": 1},
                details="the delivery must hold exactly one changed solid",
            )
        now = narrow_slot_area(Mesh(matching.candidate[matching.others[0]]), parsed.gap_mm)
        today = narrow_slot_area(
            Mesh(SolidModel.from_step(hidden_dir / parsed.original)), parsed.gap_mm
        )
        added = now - today
        return CheckResult(
            name=self.name,
            passed=added <= parsed.max_added_mm2,
            measured={
                "slot_mm2": round(now, 1),
                "original_mm2": round(today, 1),
                "added_mm2": round(added, 1),
            },
            expected={"gap_mm": parsed.gap_mm, "max_added_mm2": parsed.max_added_mm2},
            details=""
            if added <= parsed.max_added_mm2
            else "the changed part has gaps narrower than the tool's steel can be, which the original does not have",
        )


def unreached_one_tool(solid: Mesh, off_mm: float = 0.03) -> float:
    """Area of the solid's surface that a tool opening along x cannot form, the solid taken as one moulding between a core and a cavity
    that meet wherever suits: a point is unreached when the straight lines from it along +x and along -x both run into the solid. Lines
    start ``off_mm`` off the surface, so a wall that stands square to the opening (no draft) still counts as reached."""
    points, areas, normals = solid.samples_with_normals(solid.lo - 1.0, solid.hi + 1.0)
    tree = _ray_tree([solid])
    hits, cells = vtkPoints(), vtkIdList()
    lo, hi = float(solid.lo[0]) - 1.0, float(solid.hi[0]) + 1.0
    area = 0.0
    for point, size, normal in zip(points, areas, normals, strict=True):
        start = point + off_mm * normal
        if tree.IntersectWithLine(
            start, np.array([hi, start[1], start[2]]), hits, cells
        ) and tree.IntersectWithLine(start, np.array([lo, start[1], start[2]]), hits, cells):
            area += float(size)
    return area


def newly_unreached_one_tool(
    solid: Mesh, original: Mesh, off_mm: float = 0.03, same_mm: float = 0.05
) -> float:
    """Area of the solid's surface that a tool opening along x cannot form (as ``unreached_one_tool``) and that the original does not
    have: each unreached point is asked of the original too, from the same place. A point on surface the two share (within ``same_mm``)
    that the original's own lines do not reach either is the original's (its side-core feature) and is not counted. Taking the two parts'
    totals apart instead reads the original's 800 mm2 twice on two different meshes, and the difference of those wandered by 20 mm2
    (28 Nov 2026) on a housing changed in two small places."""
    points, areas, normals = solid.samples_with_normals(solid.lo - 1.0, solid.hi + 1.0)
    tree, before = _ray_tree([solid]), _ray_tree([original])
    hits, cells = vtkPoints(), vtkIdList()
    lo, hi = (
        min(float(solid.lo[0]), float(original.lo[0])) - 1.0,
        max(float(solid.hi[0]), float(original.hi[0])) + 1.0,
    )
    starts = points + off_mm * normals
    unreached = np.zeros(len(points), dtype=bool)
    for k, start in enumerate(starts):
        unreached[k] = bool(
            tree.IntersectWithLine(start, np.array([hi, start[1], start[2]]), hits, cells)
            and tree.IntersectWithLine(start, np.array([lo, start[1], start[2]]), hits, cells)
        )
    shared = np.zeros(len(points), dtype=bool)
    shared[unreached] = np.abs(original.signed_distance(points[unreached])) <= same_mm
    area = 0.0
    for k in np.flatnonzero(unreached):
        start = starts[k]
        if (
            shared[k]
            and before.IntersectWithLine(start, np.array([hi, start[1], start[2]]), hits, cells)
            and before.IntersectWithLine(start, np.array([lo, start[1], start[2]]), hits, cells)
        ):
            continue
        area += float(areas[k])
    return area


class ReleasesFromOneToolParams(Layout):
    original: FileName  # the changed part as the original has it
    max_added_mm2: float = Field(
        ge=0.0
    )  # how much unreached surface that the original does not have the delivery may have


class ReleasesFromOneTool(Verifier):
    """The changed part can still be moulded in the tool that opens along x, with the side actions the original needs and no new one: it
    has no surface that a straight line along x cannot reach, other than what the original has."""

    @property
    def name(self) -> str:
        return "releases_from_one_tool"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = ReleasesFromOneToolParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        matching = match_fixed(hidden_dir / parsed.fixed, candidate_step_path, _layout(parsed))
        if len(matching.others) != 1:
            return CheckResult(
                name=self.name,
                passed=False,
                measured={"other_solids": len(matching.others)},
                expected={"other_solids": 1},
                details="the delivery must hold exactly one changed solid",
            )
        added = newly_unreached_one_tool(
            Mesh(matching.candidate[matching.others[0]]),
            Mesh(SolidModel.from_step(hidden_dir / parsed.original)),
        )
        return CheckResult(
            name=self.name,
            passed=added <= parsed.max_added_mm2,
            measured={"added_mm2": round(added, 1)},
            expected={"max_added_mm2": parsed.max_added_mm2},
            details=""
            if added <= parsed.max_added_mm2
            else "the changed part has surface that the tool opening along x cannot form, which the original does not have",
        )


def undrafted_new_wall_area(
    solid: SolidModel,
    original: Mesh,
    min_draft_deg: float,
    straight_bore_radius_mm: float,
    new_from_mm: float = 0.05,
) -> float:
    """Area of the solid's surface that stands at less than ``min_draft_deg`` to x and is not surface of the original (further than
    ``new_from_mm`` from it). Faces are taken one by one from the exact model: a round bore or pin along x of radius up to
    ``straight_bore_radius_mm`` is left out (pilot bores are moulded straight); every other face is cut into triangles for its area, and
    each triangle is a wall when the surface's own normal at the triangle's middle is within ``min_draft_deg`` of square to x.

    The normal is the surface's, not the triangle's: on 28 Nov 2026 a delivered boss that is a cone of exactly 0.7 degrees read 8.3 mm2
    "under 0.3 degrees" by its triangles (thin ones at the cone's end lean as they like), and a sound part failed on it."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepLProp import BRepLProp_SLProps
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.TopLoc import TopLoc_Location

    limit = np.sin(np.radians(min_draft_deg))
    BRepMesh_IncrementalMesh(solid.shape.wrapped, MESH_TOLERANCE_MM, False, 0.2, True)
    centres, sizes = [], []
    for face in solid.shape.Faces():
        surface = BRepAdaptor_Surface(face.wrapped)
        if surface.GetType() == GeomAbs_Cylinder:
            cylinder = surface.Cylinder()
            if (
                cylinder.Radius() <= straight_bore_radius_mm
                and abs(cylinder.Axis().Direction().X()) > 0.9999
            ):
                continue
        location = TopLoc_Location()
        mesh = BRep_Tool.Triangulation_s(face.wrapped, location)
        if mesh is None or mesh.NbTriangles() == 0 or not mesh.HasUVNodes():
            continue
        move = location.Transformation()
        nodes = np.array(
            [
                [q.X(), q.Y(), q.Z()]
                for q in (mesh.Node(i).Transformed(move) for i in range(1, mesh.NbNodes() + 1))
            ]
        )
        uv = np.array(
            [[q.X(), q.Y()] for q in (mesh.UVNode(i) for i in range(1, mesh.NbNodes() + 1))]
        )
        triangles = np.array([mesh.Triangle(i).Get() for i in range(1, mesh.NbTriangles() + 1)]) - 1
        corners = nodes[triangles]
        twice = np.linalg.norm(
            np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
        )
        middle = uv[triangles].mean(axis=1)
        for k in np.flatnonzero(twice > 1e-12):
            at = BRepLProp_SLProps(surface, float(middle[k, 0]), float(middle[k, 1]), 1, 1e-9)
            if at.IsNormalDefined() and abs(at.Normal().X()) < limit:
                centres.append(corners[k].mean(axis=0))
                sizes.append(0.5 * twice[k])
    if not centres:
        return 0.0
    centres, sizes = np.array(centres), np.array(sizes)
    return float(sizes[np.abs(original.signed_distance(centres)) > new_from_mm].sum())


class WallsDraftedParams(Layout):
    original: FileName  # the changed part as the original has it
    min_draft_deg: float = Field(gt=0.0)
    straight_bore_radius_mm: float = Field(ge=0.0)
    max_undrafted_mm2: float = Field(
        ge=0.0
    )  # new wall without draft that is let through: the reading's own noise and edges of no size


class WallsDrafted(Verifier):
    """New walls of the changed part carry draft: surface that the original does not have and that stands at less than the least draft
    to x is no more than a trifle. Round bores and pins along x up to the stated radius are straight in the original and may be here."""

    @property
    def name(self) -> str:
        return "walls_drafted"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = WallsDraftedParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        matching = match_fixed(hidden_dir / parsed.fixed, candidate_step_path, _layout(parsed))
        if len(matching.others) != 1:
            return CheckResult(
                name=self.name,
                passed=False,
                measured={"other_solids": len(matching.others)},
                expected={"other_solids": 1},
                details="the delivery must hold exactly one changed solid",
            )
        area = undrafted_new_wall_area(
            matching.candidate[matching.others[0]],
            Mesh(SolidModel.from_step(hidden_dir / parsed.original)),
            parsed.min_draft_deg,
            parsed.straight_bore_radius_mm,
        )
        return CheckResult(
            name=self.name,
            passed=area <= parsed.max_undrafted_mm2,
            measured={"undrafted_new_wall_mm2": round(area, 1)},
            expected={
                "min_draft_deg": parsed.min_draft_deg,
                "max_undrafted_mm2": parsed.max_undrafted_mm2,
            },
            details=""
            if area <= parsed.max_undrafted_mm2
            else "the changed part has new walls without the draft the rest of the part has",
        )


VERIFIERS = [
    PartsUnchanged(),
    NoNewOverlap(),
    JointsHold(),
    StillSeated(),
    RunningClearance(),
    ReworkIsLocal(),
    StaysEnclosed(),
    FastenersDrivable(),
    ThreadsHold(),
    StaysNear(),
    WallsHold(),
    ReleasesAlongX(),
    NoNarrowSlots(),
    ReleasesFromOneTool(),
    WallsDrafted(),
]
