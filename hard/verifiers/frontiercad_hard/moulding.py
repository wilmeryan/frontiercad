"""Checks on a part that is injection moulded in a two-plate tool, and on an enclosure.

``mouldable`` works on a triangle mesh of the part and the line the tool opens along:

* draft: every face has to lean away from the line of draw by ``min_draft_deg``, or be
  across it; a face that runs along the draw drags on the tool;
* undercuts: a face that looks up must see straight out along +draw, one that looks
  down along -draw; anything in the way needs a side action the tool does not have;
* thin walls: from a point on the surface straight in through the plastic, the far
  side must be at least ``min_wall_mm`` away;
* thick sections: no ball larger than ``max_section_mm`` fits inside the plastic.

``shields`` shoots rays out from a protected box, sideways and downward, and wants each
to end in the part, apart from rays that leave through a listed opening.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

import cadquery as cq
import numpy as np
from frontiercad_hard.loads import material_cells
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, JsonValue
from scipy import ndimage

from frontiercad.geometry.model import SolidModel, Vec3
from frontiercad.verifiers.base import CheckResult, Verifier

Array = NDArray[np.float64]
MESH_TOLERANCE_MM, MESH_ANGLE_RAD = 0.05, 0.2
SAMPLES = 12000
SEED = 20261110
# Rays start this far off the mesh: more than the mesh's own error, so that a ray from one
# flat triangle of a cone does not at once meet its neighbour.
RAY_START_MM = MESH_TOLERANCE_MM + 0.01
# A hit nearer than this, straight in through the plastic, is the wedge at a sharp edge.
EDGE_WEDGE_MM = 0.15
CHUNK = 64


class Mesh:
    """The part's surface as triangles, each with its area and the outward normal of the
    true surface at its middle (a flat triangle on a cone leans less than the cone)."""

    def __init__(self, model: SolidModel) -> None:
        corners: list[Array] = []
        normals: list[Array] = []
        for face in model.shape.Faces():
            vertices, triangles = face.tessellate(MESH_TOLERANCE_MM, MESH_ANGLE_RAD)
            if not triangles:
                continue
            tri = np.array([v.toTuple() for v in vertices])[np.asarray(triangles, dtype=int)]
            corners.append(tri)
            middles = tri.mean(axis=1)
            normals.append(np.array([face.normalAt(cq.Vector(*m)).toTuple() for m in middles]))
        self.corners: Array = np.concatenate(corners)
        self.normals: Array = np.concatenate(normals)
        edges = self.corners[:, 1:] - self.corners[:, :1]
        self.areas: Array = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1) / 2
        keep = self.areas > 1e-10
        self.corners, self.normals, self.areas = (
            self.corners[keep],
            self.normals[keep],
            self.areas[keep],
        )

    def sample(self, count: int) -> tuple[Array, NDArray[np.intp]]:
        """``count`` points spread evenly over the surface, and the triangle each is on."""
        rng = np.random.default_rng(SEED)
        index = rng.choice(len(self.areas), size=count, p=self.areas / self.areas.sum())
        u, v = rng.random(count), rng.random(count)
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        a, b, c = (self.corners[index, k] for k in range(3))
        return a + u[:, None] * (b - a) + v[:, None] * (c - a), index

    def first_hit(
        self, origins: Array, directions: Array, entering: bool = False
    ) -> tuple[Array, NDArray[np.intp]]:
        """How far each ray travels before it meets the surface (inf if it never does),
        and the triangle it meets.

        With ``entering`` only the places where the ray goes into the material count. A
        ray that starts just off a face in a tight corner can begin inside the neighbouring
        wall; its way out of that wall is not something standing in the way."""
        a = self.corners[:, 0]
        e1, e2 = self.corners[:, 1] - a, self.corners[:, 2] - a
        out = np.full(len(origins), np.inf)
        met = np.zeros(len(origins), dtype=np.intp)
        for start in range(0, len(origins), CHUNK):
            o = origins[start : start + CHUNK, None, :]
            d = directions[start : start + CHUNK, None, :]
            p = np.cross(d, e2[None])
            det = np.einsum("ntk,tk->nt", p, e1)
            ok = np.abs(det) > 1e-12
            inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
            s = o - a[None]
            u = np.einsum("ntk,ntk->nt", s, p) * inv
            q = np.cross(s, e1[None])
            v = np.einsum("ntk,ntk->nt", np.broadcast_to(d, q.shape), q) * inv
            t = np.einsum("ntk,tk->nt", q, e2) * inv
            hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6)
            if entering:
                hit &= np.einsum("ntk,tk->nt", np.broadcast_to(d, q.shape), self.normals) < 0
            reach = np.where(hit, t, np.inf)
            met[start : start + CHUNK] = reach.argmin(axis=1)
            out[start : start + CHUNK] = reach.min(axis=1)
        return out, met

    def thin_fraction(self, min_wall_mm: float, count: int = SAMPLES) -> float:
        """The share of the surface with less than ``min_wall_mm`` of metal behind it.

        From each sampled point a ray goes straight in. A very short way through is
        normally the wedge at a sharp edge and is not counted; it is counted when the
        ray leaves through a face that looks the opposite way, which is a foil."""
        points, on = self.sample(count)
        normals = self.normals[on]
        through, met = self.first_hit(points - RAY_START_MM * normals, -normals)
        foil = np.einsum("nk,nk->n", normals, self.normals[met]) < -0.9
        return float(
            ((through < min_wall_mm - RAY_START_MM) & ((through > EDGE_WEDGE_MM) | foil)).mean()
        )


class BoxSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    min: Vec3
    max: Vec3

    def holds(self, points: Array) -> NDArray[np.bool_]:
        return np.all((points >= np.asarray(self.min)) & (points <= np.asarray(self.max)), axis=1)


class Hole(BaseModel):
    """A round hole along a coordinate axis, through ``point``, between two positions
    ``along`` that axis. Anything within ``slack_mm`` outside its radius counts as its wall."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    point: Vec3
    axis: int = Field(ge=0, le=2)
    radius_mm: float = Field(gt=0.0)
    along: tuple[float, float]
    slack_mm: float = Field(default=0.1, ge=0.0)

    def holds(self, points: Array) -> NDArray[np.bool_]:
        """Which points lie on the wall of the hole (or inside it)."""
        across = [i for i in range(3) if i != self.axis]
        off = points[:, across] - np.asarray(self.point)[across]
        depth = points[:, self.axis]
        within = (depth >= self.along[0]) & (depth <= self.along[1])
        return within & (np.linalg.norm(off, axis=1) <= self.radius_mm + self.slack_mm)


class MouldSetup(BaseModel):
    """The moulder's limits. ``draws`` are the lines the tool may open along; the part
    passes if it can be moulded along any one of them."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    draws: tuple[Vec3, ...] = Field(default=((0.0, 0.0, 1.0),), min_length=1)
    min_draft_deg: float = Field(gt=0.0)
    draft_allowance_deg: float = Field(default=0.1, ge=0.0)
    max_undrafted_mm2: float = Field(default=8.0, ge=0.0)
    max_undercut_mm2: float = Field(default=8.0, ge=0.0)
    min_wall_mm: float = Field(gt=0.0)
    max_thin_fraction: float = Field(default=0.01, ge=0.0)
    max_section_mm: float = Field(gt=0.0)
    cell_mm: float = Field(default=0.25, gt=0.0)
    # For a casting that is machined afterwards: faces inside a ``drilled`` cylinder or a
    # ``machined`` box are cut later, so they need no draft and no way out of the tool.
    drilled: tuple[Hole, ...] = ()
    machined: tuple[BoxSpec, ...] = ()


class MouldAnalysis(BaseModel):
    """The figures are for ``draw``, the line of draw that comes closest to passing."""

    model_config = ConfigDict(frozen=True)

    draw: Vec3
    undrafted_mm2: float
    undercut_mm2: float
    thin_fraction: float
    thickest_section_mm: float
    passed: bool


def analyse_moulding(model: SolidModel, setup: MouldSetup) -> MouldAnalysis:
    mesh = Mesh(model)
    points, on = mesh.sample(SAMPLES)
    normals = mesh.normals[on]
    each = float(mesh.areas.sum()) / SAMPLES  # the area one sample stands for
    thin = mesh.thin_fraction(setup.min_wall_mm)
    thickest = thickest_section(model, setup.cell_mm)
    sound = thin <= setup.max_thin_fraction and thickest <= setup.max_section_mm
    middles = mesh.corners.mean(axis=1)
    machined = np.zeros(len(middles), dtype=bool)
    for cut in (*setup.machined, *setup.drilled):
        machined |= cut.holds(middles)
    best: MouldAnalysis | None = None
    for direction in setup.draws:
        draw = np.asarray(direction, dtype=float)
        lean = np.degrees(np.arcsin(np.clip(np.abs(mesh.normals @ draw), 0.0, 1.0)))
        drafted = lean >= setup.min_draft_deg - setup.draft_allowance_deg
        drafted |= machined
        undrafted = float(mesh.areas[~drafted].sum())
        # Each drafted face has to see out the way it looks.
        way = np.sign(normals @ draw)[:, None] * draw[None, :]
        check = drafted[on] & ~machined[on]
        start = points + RAY_START_MM * normals
        undercut = (
            float(np.isfinite(mesh.first_hit(start[check], way[check], entering=True)[0]).sum())
            * each
        )
        result = MouldAnalysis(
            draw=direction,
            undrafted_mm2=round(undrafted, 3),
            undercut_mm2=round(undercut, 3),
            thin_fraction=round(thin, 5),
            thickest_section_mm=round(thickest, 3),
            passed=sound
            and undrafted <= setup.max_undrafted_mm2
            and undercut <= setup.max_undercut_mm2,
        )
        if result.passed:
            return result
        if best is None or undrafted + undercut < best.undrafted_mm2 + best.undercut_mm2:
            best = result
    assert best is not None
    return best


def thickest_section(model: SolidModel, size: float) -> float:
    """The diameter of the largest ball that fits in the part, a cell on the low side."""
    box = model.bounding_box
    origin = tuple(box.min[i] - 2 * size - 0.0137 for i in range(3))
    cells = tuple(math.ceil((box.max[i] - origin[i]) / size) + 2 for i in range(3))
    inside = material_cells(model, origin, cells, size)
    depth = float(ndimage.distance_transform_edt(inside).max())
    return max(0.0, 2 * (depth - 0.5) * size)


class Mouldable(Verifier):
    """Passes when the part can be moulded in a two-plate tool opening along one of ``draws``:
    drafted, free of undercuts, no wall under ``min_wall_mm`` and no section over
    ``max_section_mm``. The parameters are a ``MouldSetup``."""

    @property
    def name(self) -> str:
        return "mouldable"

    def run(
        self,
        candidate_step_path: Path,
        hidden_dir: Path,
        params: Mapping[str, JsonValue],
    ) -> CheckResult:
        setup = MouldSetup.model_validate(params)
        analysis = analyse_moulding(self.load_candidate(candidate_step_path), setup)
        return CheckResult(
            name=self.name,
            passed=analysis.passed,
            measured=analysis.model_dump(mode="json"),
            expected={
                "max_undrafted_mm2": setup.max_undrafted_mm2,
                "max_undercut_mm2": setup.max_undercut_mm2,
                "max_thin_fraction": setup.max_thin_fraction,
                "max_section_mm": setup.max_section_mm,
            },
        )


class ShieldsParams(BaseModel):
    """Rays leave the faces of ``protect`` at right angles, from a grid ``spacing_mm``
    apart: from the four upright faces and from the underside. A ray is excused if its
    start lies in one of ``openings``. The rest must meet the part within ``reach_mm``."""

    model_config = ConfigDict(extra="forbid")

    protect: BoxSpec
    openings: tuple[BoxSpec, ...] = ()
    spacing_mm: float = Field(default=1.0, gt=0.0)
    reach_mm: float = Field(gt=0.0)
    max_open_rays: int = Field(default=0, ge=0)


class Shields(Verifier):
    """Passes when the part closes off the sides and underside of the ``protect`` box."""

    @property
    def name(self) -> str:
        return "shields"

    def run(
        self,
        candidate_step_path: Path,
        hidden_dir: Path,
        params: Mapping[str, JsonValue],
    ) -> CheckResult:
        parsed = ShieldsParams.model_validate(params)
        mesh = Mesh(self.load_candidate(candidate_step_path))
        origins, directions = shield_rays(parsed.protect, parsed.spacing_mm)
        excused = np.zeros(len(origins), dtype=bool)
        for opening in parsed.openings:
            excused |= opening.holds(origins)
        reach = mesh.first_hit(origins[~excused], directions[~excused])[0]
        open_ = reach > parsed.reach_mm
        escaped = origins[~excused][open_]
        return CheckResult(
            name=self.name,
            passed=int(open_.sum()) <= parsed.max_open_rays,
            measured={
                "rays": int((~excused).sum()),
                "open_rays": int(open_.sum()),
                "first_open_starts": [[round(float(v), 2) for v in p] for p in escaped[:5]],
            },
            expected={"max_open_rays": parsed.max_open_rays},
        )


def shield_rays(box: BoxSpec, spacing: float) -> tuple[Array, Array]:
    def spread(low: float, high: float) -> Array:
        count = max(1, round((high - low) / spacing))
        return low + (np.arange(count) + 0.5) * (high - low) / count

    xs, ys, zs = (spread(box.min[i], box.max[i]) for i in range(3))
    origins: list[Array] = []
    directions: list[Array] = []

    def face(points: Array, direction: Vec3) -> None:
        origins.append(points)
        directions.append(np.tile(np.asarray(direction, dtype=float), (len(points), 1)))

    yz = np.array([(y, z) for y in ys for z in zs])
    xz = np.array([(x, z) for x in xs for z in zs])
    xy = np.array([(x, y) for x in xs for y in ys])
    face(np.column_stack([np.full(len(yz), box.min[0]), yz]), (-1.0, 0.0, 0.0))
    face(np.column_stack([np.full(len(yz), box.max[0]), yz]), (1.0, 0.0, 0.0))
    face(np.column_stack([xz[:, 0], np.full(len(xz), box.min[1]), xz[:, 1]]), (0.0, -1.0, 0.0))
    face(np.column_stack([xz[:, 0], np.full(len(xz), box.max[1]), xz[:, 1]]), (0.0, 1.0, 0.0))
    face(np.column_stack([xy, np.full(len(xy), box.min[2])]), (0.0, 0.0, -1.0))
    return np.concatenate(origins), np.concatenate(directions)


VERIFIERS = [Mouldable(), Shields()]
