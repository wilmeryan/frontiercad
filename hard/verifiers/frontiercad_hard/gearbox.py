"""Checks on a screwed-together gearbox handed in as one STEP file, every part a solid in
its place, against a company design guide (DG-07 in the task).

The solids are sorted by shape, never by name or order:

* the *fixed* parts (the purchased shafts with their gears, and a piece of the customer's
  machine) must be in the file exactly as given, where they were;
* a solid with the volume, area and principal moments of a catalogue part is that part,
  wherever it sits (bearings, shaft seals, socket head cap screws and screw plugs);
* everything else is a *custom* part: the case and the cover.

Conventions of the model, all stated to the agent: nominal sizes throughout; a thread is a
plain cylinder, so a screw's shank and its tapped hole coincide; a bearing or a seal is one
solid ring.

``parts_as_supplied``  fixed parts present, the stated number of custom parts, and the
                       custom parts changed by no more than a stated volume.
``screws_work``        each screw: head seated on one part, counterbore of catalogue size,
                       clearance hole through what it clamps, thread engaged in another
                       part, hole deeper than the screw, and a straight way in for the key.
``bearings_seated``    each bearing: on a journal, against the shaft's shoulder, its outer
                       ring in a bore of its own diameter with a shoulder behind it, and
                       the housing clear of its inner ring.
``shafts_located``     each shaft with its bearings can move along its axis by an amount
                       inside a band, and no further.
``bearings_last``      rating life of every bearing under the stated forces, and the wall
                       left between two seats side by side.
``goes_together``      the parts can be taken apart one at a time along x, y or z (so they
                       can be put together), and each seal can be drawn outwards with
                       everything else in place.
``runs_clear``         a gap between each turning shaft and everything that stands still.
``oil_tight``          no straight line from stated points inside leaves without meeting a
                       part, and each shaft has one seal fitted on it and in a custom part.
``joint_screwed``      no point of a joint face between custom parts is far from a screw.
``parts_given``        for a design from nothing: fixed parts present, a stated number of
                       custom parts, each a sound solid with no closed cavity, and their
                       mass within a limit.
``fits_space``         everything but the given parts lies inside a box.
``stands_on_base``     a foot of stated thickness on the machine's base at each of its
                       tapped holes, a clearance hole through it, room for head and key.
``walls_thick_enough`` no section of a custom part thinner than a limit, measured square
                       to its flat faces.
``plugs_fitted``       each screw plug screwed into one custom part and open to the inside;
                       one low enough to drain the sump, another above the shafts.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import cadquery as cq
import numpy as np
from numpy.typing import NDArray
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.GProp import GProp_GProps
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from frontiercad.geometry.model import SolidModel, Vec3
from frontiercad.tasks.models import FileName
from frontiercad.verifiers.base import CandidateError, CheckResult, Verifier
from frontiercad_hard.fabricated import flat_faces
from frontiercad_hard.moulding import Mesh
from frontiercad_hard.real_assembly import Layout, match_fixed

Array = NDArray[np.float64]

SAME_PART = 2e-4  # relative difference in volume, area and moments of one catalogue part
ON_AXIS_MM, ON_AXIS = 0.01, 1e-5  # a part is on a shaft when its axis is the shaft's
OFF = 0.05  # probe points stand this far off the surface they test
RING = 12  # probe points round a circle
STATION_MM = 0.25  # spacing of the stations along a screw's shank
MESH_MM, MESH_RAD = 0.02, 0.2
INSET_MM = 0.05  # sample points for travel are moved this far into their own part
RANDOM_SAMPLES = 4000
LARGEST_TRIANGLES = 3000  # these also get four points each
CELL_MM = 4.0
SEED = 20261113
CURVED_SPACING = 1.5  # curved faces are sampled this many times coarser than flat ones
CURVED_INSET = 0.08  # their rays start this far inside: more than the mesh stands off the true face
OVERLAP_MM3 = 0.01
GAP_SAMPLES = 40000
PROFILE_MM = 0.25  # a turning shaft's outline is taken in slices this thick
AXES = (
    (0.0, 0.0, 1.0),
    (0.0, 0.0, -1.0),
    (1.0, 0.0, 0.0),
    (-1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, -1.0, 0.0),
)


def signature(model: SolidModel) -> list[float]:
    """Volume, area and the three principal second moments: the same wherever the solid sits."""
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(model.shape.wrapped, props)
    m = props.MatrixOfInertia()
    moments = np.linalg.eigvalsh(np.array([[m.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)]))
    return [props.Mass(), model.surface_area, *(float(v) for v in moments)]


class Force(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    force_n: Vec3
    at_mm: float  # where along the shaft's axis, measured from ``point``


class ShaftSpec(BaseModel):
    """A shaft that turns about the line through ``point`` along ``direction``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    point: Vec3
    direction: Vec3
    speed_rpm: float = Field(gt=0.0)
    forces: tuple[Force, ...]


class SceneParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fixed: FileName  # the shafts and the machine's parts, as given
    catalogue: FileName  # tables and signatures of the catalogue parts
    shafts: tuple[ShaftSpec, ...] = Field(min_length=1)


@dataclass
class Item:
    """A catalogue part found in the delivery. ``u`` is its axis; ``lo`` and ``hi`` are its
    ends along the axis measured from ``p``. A screw's ``u`` runs from its end to its head."""

    designation: str
    data: dict[str, float]
    model: SolidModel
    p: Array
    u: Array
    lo: float
    hi: float

    def at(self, t: float) -> Array:
        return self.p + t * self.u

    def ring(self, t: float, radius: float, count: int = RING) -> Array:
        e1 = np.cross(self.u, (1.0, 0.0, 0.0) if abs(self.u[0]) < 0.9 else (0.0, 1.0, 0.0))
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(self.u, e1)
        angles = (np.arange(count) + 0.5) * 2 * math.pi / count
        return self.at(t) + radius * (np.cos(angles)[:, None] * e1 + np.sin(angles)[:, None] * e2)


@dataclass
class Scene:
    solids: list[SolidModel]
    shafts: list[tuple[ShaftSpec, int]]  # each with the index of its solid
    machine: list[int]
    custom: list[int]
    bearings: dict[int, Item] = field(default_factory=dict)
    seals: dict[int, Item] = field(default_factory=dict)
    screws: dict[int, Item] = field(default_factory=dict)
    plugs: dict[int, Item] = field(default_factory=dict)
    missing_fixed: int = 0
    meshes: dict[int, Surface] = field(default_factory=dict)

    def inside(self, point: Array, among: list[int]) -> int | None:
        """Which of the solids ``among`` has the point in its material."""
        x, y, z = (float(v) for v in point)
        for i in among:
            box = self.solids[i].bounding_box
            if all(
                box.min[k] - 0.1 <= (x, y, z)[k] <= box.max[k] + 0.1 for k in range(3)
            ) and self.solids[i].contains((x, y, z)):
                return i
        return None

    def all_inside(self, points: Array, among: list[int]) -> int | None:
        """The one solid of ``among`` that holds every point, if there is one."""
        found = {self.inside(p, among) for p in points}
        return found.pop() if len(found) == 1 else None

    def any_inside(self, points: Array, among: list[int]) -> bool:
        return any(self.inside(p, among) is not None for p in points)

    def on_shaft(self, item: Item) -> int | None:
        """Index into ``shafts`` of the shaft whose axis is the item's."""
        for k, (spec, _) in enumerate(self.shafts):
            u = np.asarray(spec.direction) / np.linalg.norm(spec.direction)
            rel = item.p - np.asarray(spec.point)
            if (
                1 - abs(float(u @ item.u)) < ON_AXIS
                and np.linalg.norm(rel - (rel @ u) * u) < ON_AXIS_MM
            ):
                return k
        return None

    def mesh(self, i: int) -> Surface:
        if i not in self.meshes:
            self.meshes[i] = Surface(self.solids[i])
        return self.meshes[i]

    def everything_but(self, *leave_out: int) -> list[int]:
        return [i for i in range(len(self.solids)) if i not in leave_out]


def _pose(model: SolidModel) -> tuple[Array, Array, float, float, float, float] | None:
    """Axis of a turned part from its first cylindrical face, its ends along the axis and
    the largest radius near each end."""
    cylinders = model.cylinder_faces()
    if not cylinders:
        return None
    p, u = np.asarray(cylinders[0].origin), np.asarray(cylinders[0].direction)
    vertices = np.asarray(model.triangles(0.05, 0.3)[0])
    t = (vertices - p) @ u
    radius = np.linalg.norm(vertices - p - t[:, None] * u, axis=1)
    lo, hi = float(t.min()), float(t.max())
    return p, u, lo, hi, float(radius[t < lo + 0.5].max()), float(radius[t > hi - 0.5].max())


_SCENES: dict[tuple[str, str, float], Scene] = {}


def load_scene(candidate: Path, hidden: Path, params: SceneParams) -> Scene:
    key = (str(candidate), str(hidden / params.fixed), candidate.stat().st_mtime)
    if key in _SCENES:
        return _SCENES[key]
    catalogue = json.loads((hidden / params.catalogue).read_text())
    matching = match_fixed(hidden / params.fixed, candidate, Layout(fixed=params.fixed))
    solids = matching.candidate
    others = set(matching.others)
    fixed = [i for i in range(len(solids)) if i not in others]
    scene = Scene(
        solids=solids, shafts=[], machine=[], custom=[], missing_fixed=len(matching.missing)
    )
    for spec in params.shafts:
        on = [
            i for i in fixed if solids[i].distance_to_axis(spec.point, spec.direction) < ON_AXIS_MM
        ]
        if len(on) != 1:
            raise CandidateError(f"the {spec.name} is not in the model as it was given")
        scene.shafts.append((spec, on[0]))
    turning = {i for _, i in scene.shafts}
    scene.machine = [i for i in fixed if i not in turning]
    prints = {name: np.asarray(values) for name, values in catalogue["signatures"].items()}
    for i in sorted(others):
        mine = np.asarray(signature(solids[i]))
        name = next(
            (
                n
                for n, want in prints.items()
                if np.all(np.abs(mine - want) <= SAME_PART * np.abs(want))
            ),
            None,
        )
        pose = _pose(solids[i]) if name else None
        if name is None or pose is None:
            scene.custom.append(i)
            continue
        p, u, lo, hi, r_lo, r_hi = pose
        kind = next(
            k for k in ("bearings", "seals", "screws", "plugs") if name in catalogue.get(k, {})
        )
        if kind in ("screws", "plugs") and r_lo > r_hi:  # head at the low end: turn the axis round
            u, lo, hi = -u, -hi, -lo
        getattr(scene, kind)[i] = Item(name, catalogue[kind][name], solids[i], p, u, lo, hi)
    _SCENES.clear()
    _SCENES[key] = scene
    return scene


# --- surfaces, and how far a part can travel ------------------------------------------------


class Surface:
    """A solid's surface as triangles with the outward normal of each, and sample
    points just inside the material: four on each of the largest triangles and some
    spread at random."""

    def __init__(self, model: SolidModel) -> None:
        corners, normals = [], []
        # Meshed here with an absolute tolerance: the library's own call takes the
        # tolerance as a share of each face's size, and a coarse round bore then stands
        # further inside the true one than the sample points are moved.
        BRepTools.Clean_s(model.shape.wrapped)
        BRepMesh_IncrementalMesh(model.shape.wrapped, MESH_MM, False, MESH_RAD, True)
        for face in model.shape.Faces():
            vertices, triangles = face.tessellate(MESH_MM, MESH_RAD)
            if not triangles:
                continue
            tri = np.array([v.toTuple() for v in vertices])[np.asarray(triangles, dtype=int)]
            flat = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            size = np.linalg.norm(flat, axis=1)
            tri, flat, size = tri[size > 1e-12], flat[size > 1e-12], size[size > 1e-12]
            if not len(tri):
                continue
            # The triangles of a face all wind one way: ask the face once which way is out.
            biggest = int(size.argmax())
            true = np.array(face.normalAt(cq.Vector(*tri[biggest].mean(axis=0))).toTuple())
            corners.append(tri)
            normals.append(flat / size[:, None] * (1.0 if flat[biggest] @ true > 0 else -1.0))
        self.corners: Array = np.concatenate(corners)
        self.normals: Array = np.concatenate(normals)
        edges = self.corners[:, 1:] - self.corners[:, :1]
        areas = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1) / 2
        keep = areas > 1e-10
        self.corners, self.normals, self.areas = self.corners[keep], self.normals[keep], areas[keep]
        big = np.argsort(-self.areas)[:LARGEST_TRIANGLES]
        middle = self.corners[big].mean(axis=1)
        spread, index = self.spread(RANDOM_SAMPLES)
        on = [middle, *(0.9 * self.corners[big, k] + 0.1 * middle for k in range(3)), spread]
        self.sample_normals: Array = np.concatenate([self.normals[big]] * 4 + [self.normals[index]])
        self.surface_points: Array = np.concatenate(on)
        self.samples: Array = self.surface_points - INSET_MM * self.sample_normals
        self.low, self.high = (
            self.corners.reshape(-1, 3).min(axis=0),
            self.corners.reshape(-1, 3).max(axis=0),
        )

    def spread(self, count: int) -> tuple[Array, NDArray[np.intp]]:
        """``count`` points spread evenly over the surface, and the triangle each is on."""
        rng = np.random.default_rng(SEED)
        index = rng.choice(len(self.areas), size=count, p=self.areas / self.areas.sum())
        w = rng.dirichlet((1.0, 1.0, 1.0), count)
        return np.einsum("nk,nkj->nj", w, self.corners[index]), index


def _frame(d: Array) -> tuple[Array, Array]:
    e1 = np.cross(d, (1.0, 0.0, 0.0) if abs(d[0]) < 0.9 else (0.0, 1.0, 0.0))
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(d, e1)


def _nearest(
    flat: Array, depth: Array, a: Array, h: Array, out: Array, rows: NDArray[np.intp]
) -> None:
    """Lower ``out[rows]`` to the distance at which each point (``flat``, ``depth``) meets
    any of the triangles (``a`` in the plane across the travel, ``h`` along it)."""
    e_ab, e_ac = a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]
    det = e_ab[:, 0] * e_ac[:, 1] - e_ab[:, 1] * e_ac[:, 0]
    step = max(1, 1_000_000 // max(1, len(a)))
    for start in range(0, len(flat), step):
        rel = flat[start : start + step, None, :] - a[None, :, 0, :]  # n, T, 2
        v = (rel[..., 0] * e_ac[:, 1] - rel[..., 1] * e_ac[:, 0]) / det
        w = (e_ab[:, 0] * rel[..., 1] - e_ab[:, 1] * rel[..., 0]) / det
        t = (
            h[:, 0]
            + v * (h[:, 1] - h[:, 0])
            + w * (h[:, 2] - h[:, 0])
            - depth[start : start + step, None]
        )
        met = (v >= 0) & (w >= 0) & (v + w <= 1) & (t > 1e-6)
        found = np.where(met, t, np.inf).min(axis=1)
        out[rows[start : start + step]] = np.minimum(out[rows[start : start + step]], found)


def hits(target: Surface, origins: Array, d: Array, entering: bool) -> Array:
    """How far each point travels along ``d`` before it meets the target's surface (inf if
    never). With ``entering``, only where it would go into the material.

    Everything is laid flat on the plane across ``d``. Triangles wider than a cell are
    tried against every point; the many small ones are sorted into square cells and tried
    only against the points of their own cell and its eight neighbours."""
    out = np.full(len(origins), np.inf)
    if not len(origins):
        return out
    facing = target.normals @ d
    use = facing < -1e-9 if entering else np.abs(facing) > 1e-9
    e1, e2 = _frame(d)
    flat = np.stack([origins @ e1, origins @ e2], axis=1)
    depth = origins @ d
    tri = target.corners[use]
    a = np.stack([tri @ e1, tri @ e2], axis=2)  # T, 3, 2
    h = tri @ d  # T, 3
    low, high = a.min(axis=1), a.max(axis=1)
    e_ab, e_ac = a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]
    sound = np.abs(e_ab[:, 0] * e_ac[:, 1] - e_ab[:, 1] * e_ac[:, 0]) > 1e-14
    near = (
        sound & np.all(high >= flat.min(axis=0), axis=1) & np.all(low <= flat.max(axis=0), axis=1)
    )
    a, h, low, high = a[near], h[near], low[near], high[near]
    if not len(a):
        return out
    wide = np.any(high - low > CELL_MM, axis=1)
    everyone = np.arange(len(origins))
    if wide.any():
        _nearest(flat, depth, a[wide], h[wide], out, everyone)
    a, h = a[~wide], h[~wide]
    if not len(a):
        return out
    corner = flat.min(axis=0) - 2 * CELL_MM
    span = int((flat.max(axis=0)[1] - corner[1]) // CELL_MM) + 4
    cell = np.floor((flat - corner) / CELL_MM).astype(np.int64)
    key = cell[:, 0] * span + cell[:, 1]
    by_key = np.argsort(key, kind="stable")
    sorted_key = key[by_key]
    home = np.floor((a.mean(axis=1) - corner) / CELL_MM).astype(np.int64)
    inside = (home[:, 0] >= 1) & (home[:, 1] >= 1) & (home[:, 1] < span - 1)
    a, h, home = a[inside], h[inside], home[inside]
    home_key = home[:, 0] * span + home[:, 1]
    order = np.argsort(home_key, kind="stable")
    cells, starts = np.unique(home_key[order], return_index=True)
    ends = [*starts[1:], len(order)]
    for c, first, last in zip(cells, starts, ends, strict=True):
        rows = np.concatenate(
            [
                by_key[slice(*np.searchsorted(sorted_key, (c + dx * span - 1, c + dx * span + 2)))]
                for dx in (-1, 0, 1)
            ]
        )
        if len(rows):
            mine = order[first:last]
            _nearest(flat[rows], depth[rows], a[mine], h[mine], out, rows)
    return out


PAST_MM = 0.03  # a meeting counts if the true solid is there this far past where the mesh was met
TRIES = 300


def _first_true(reach: Array, starts: Array, d: Array, solid: SolidModel, own: SolidModel) -> float:
    """The least of ``reach`` whose meeting is real: the mesh of a round face stands up
    to ``MESH_MM`` off the true one, so a point sliding along a bore can seem to meet it,
    and a sample at the rim of a hole can lie in the hole. Each candidate is asked of the
    true solids, nearest first: the sample must be in its own part and the meeting in the other."""
    for k in np.argsort(reach)[:TRIES]:
        if not np.isfinite(reach[k]):
            return math.inf
        here, there = starts[k], starts[k] + (reach[k] + PAST_MM) * d
        if own.contains(tuple(float(v) for v in here)) and solid.contains(
            tuple(float(v) for v in there)
        ):  # type: ignore[arg-type]
            return float(reach[k])
    return float(np.sort(reach)[min(TRIES, len(reach) - 1)]) if len(reach) else math.inf


def travel(scene: Scene, moving: list[int], standing: list[int], direction: Vec3) -> float:
    """How far the solids ``moving`` can go together along ``direction`` before any of
    them runs into one of ``standing``; inf when nothing is in the way."""
    d = np.asarray(direction, dtype=float)
    d /= np.linalg.norm(d)
    e1, e2 = _frame(d)
    best = math.inf
    for i in moving:
        mine = scene.mesh(i)
        lo2 = np.array([mine.corners.reshape(-1, 3) @ e for e in (e1, e2)]).min(axis=1)
        hi2 = np.array([mine.corners.reshape(-1, 3) @ e for e in (e1, e2)]).max(axis=1)
        for j in standing:
            other = scene.mesh(j)
            raw = hits(other, mine.samples, d, entering=True)
            met = _first_true(raw, mine.samples, d, scene.solids[j], scene.solids[i])
            ahead = math.inf
            if np.isfinite(met):
                k = int(np.flatnonzero(raw == met)[0])
                ahead = float(met - INSET_MM * (mine.sample_normals[k] @ d))
            flat = np.stack([other.samples @ e1, other.samples @ e2], axis=1)
            under = np.all((flat >= lo2) & (flat <= hi2), axis=1)
            behind = math.inf
            if under.any():
                points, normals = other.samples[under], other.sample_normals[under]
                back = hits(mine, points, -d, entering=True)
                met = _first_true(back, points, -d, scene.solids[i], scene.solids[j])
                if np.isfinite(met):
                    k = int(np.flatnonzero(back == met)[0])
                    behind = float(met + INSET_MM * (normals[k] @ d))
            best = min(best, ahead, behind)
    return max(best, 0.0)


# --- the checks ---------------------------------------------------------------------------


class PartsParams(SceneParams):
    custom: int = Field(gt=0)
    original_custom: FileName  # the custom parts as supplied
    max_changed_mm3: float = Field(gt=0.0)


class PartsAsSupplied(Verifier):
    @property
    def name(self) -> str:
        return "parts_as_supplied"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = PartsParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        problems: list[str] = []
        measured: dict[str, JsonValue] = {}
        try:
            scene = load_scene(candidate_step_path, hidden_dir, parsed)
        except CandidateError as error:
            problems.append(str(error))
        else:
            measured |= {
                "custom": len(scene.custom),
                "bearings": len(scene.bearings),
                "seals": len(scene.seals),
                "screws": len(scene.screws),
            }
            if scene.missing_fixed:
                problems.append(
                    f"{scene.missing_fixed} of the given parts are missing, moved or altered"
                )
            if len(scene.custom) != parsed.custom:
                problems.append(
                    f"{len(scene.custom)} solids are neither given parts nor catalogue parts"
                )
            else:
                mine = SolidModel.from_solids([scene.solids[i] for i in scene.custom])
                original = SolidModel.from_step(hidden_dir / parsed.original_custom)
                changed = mine.volume + original.volume - 2 * mine.common_volume(original)
                measured["changed_mm3"] = round(changed, 1)
                if changed > parsed.max_changed_mm3:
                    problems.append(f"{changed:.0f} mm3 of the custom parts changed")
        return CheckResult(
            name=self.name,
            passed=not problems,
            measured=measured,
            expected={"custom": parsed.custom, "max_changed_mm3": parsed.max_changed_mm3},
            details="; ".join(problems),
        )


class ScrewParams(SceneParams):
    min_engagement_diameters: float = Field(gt=0.0)
    runout_mm: float = Field(gt=0.0)
    access_mm: float = Field(gt=0.0)


def screw_problems(
    scene: Scene, i: int, parsed: ScrewParams
) -> tuple[list[str], float, tuple[int, int] | None]:
    screw = scene.screws[i]
    d = screw.data
    under, others = screw.lo + d["length"], scene.everything_but(i)
    problems: list[str] = []
    clamped = scene.all_inside(
        screw.ring(under - OFF, (d["clearance"] + d["head"]) / 4), scene.custom
    )
    if clamped is None:
        problems.append("head not seated on one custom part")
    round_head = np.concatenate(
        [
            screw.ring(under + h, d["counterbore"] / 2 - OFF)
            for h in (0.1, d["head_height"] / 2, d["head_height"] - 0.1)
        ]
    )
    if scene.any_inside(round_head, others):
        problems.append("something stands within the counterbore diameter round the head")
    threaded_run, run, odd = 0.0, 0.0, 0
    threaded_in: int | None = None
    for t in np.arange(under - STATION_MM / 2, screw.lo, -STATION_MM):
        thread_in = scene.all_inside(screw.ring(t, d["thread"] / 2 + OFF, 6), scene.custom)
        if thread_in is not None and thread_in != clamped:
            run += STATION_MM
            if run > threaded_run:
                threaded_run, threaded_in = run, thread_in
            continue
        run = 0.0
        if scene.any_inside(screw.ring(t, d["clearance"] / 2 - 0.02, 6), others):
            odd += 1
    if odd:
        problems.append(
            f"over {odd * STATION_MM:.2f} mm of shank the hole is neither a clearance hole nor a thread in another part"
        )
    if threaded_run < parsed.min_engagement_diameters * d["thread"] - STATION_MM:
        problems.append(f"{threaded_run:.2f} mm of thread engaged")
    beyond = [
        screw.at(screw.lo - s)[None]
        for s in np.arange(STATION_MM, parsed.runout_mm + 1e-9, STATION_MM)
    ]
    beyond += [
        screw.ring(screw.lo - s, d["thread"] / 2 - OFF, 6)
        for s in np.arange(STATION_MM, parsed.runout_mm + 1e-9, STATION_MM)
    ]
    if scene.any_inside(np.concatenate(beyond), others):
        problems.append("the hole ends too close to the screw's end")
    start = screw.at(screw.hi + 0.01)
    way = SolidModel.cylinder(
        tuple(start), tuple(screw.u), d["counterbore"] / 2 - 0.01, parsed.access_mm
    )  # type: ignore[arg-type]
    if any(
        way.boxes_overlap(scene.solids[j]) and way.common_volume(scene.solids[j]) > OVERLAP_MM3
        for j in others
    ):
        problems.append("no straight way in for the key")
    link = (clamped, threaded_in) if clamped is not None and threaded_in is not None else None
    return problems, threaded_run, link


class ScrewsWork(Verifier):
    @property
    def name(self) -> str:
        return "screws_work"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = ScrewParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        scene = load_scene(candidate_step_path, hidden_dir, parsed)
        faulty: dict[str, JsonValue] = {}
        least = math.inf
        links: list[tuple[int, int]] = []  # custom parts joined by a sound screw
        for i, screw in scene.screws.items():
            problems, engaged, link = screw_problems(scene, i, parsed)
            least = min(least, engaged)
            if link and not problems:
                links.append(link)
            if problems:
                where = ", ".join(f"{v:.1f}" for v in screw.at(screw.hi))
                faulty[f"{screw.designation} with its head at ({where})"] = "; ".join(problems)
        joined = set(scene.custom[:1])  # the custom parts that hang together through sound screws
        grew = True
        while grew:
            grew = False
            for a, b in links:
                if (a in joined) != (b in joined):
                    joined |= {a, b}
                    grew = True
        loose = len(set(scene.custom) - joined)
        return CheckResult(
            name=self.name,
            passed=bool(scene.screws) and not faulty and loose == 0,
            measured={
                "screws": len(scene.screws),
                "least_engagement_mm": None if math.isinf(least) else least,
                "faulty": faulty,
                "custom_parts_not_screwed_to_the_rest": loose,
            },
            expected={"faulty": {}},
            details=f"{len(faulty)} screw(s) at fault" if scene.screws else "no screws",
        )


class SeatParams(SceneParams):
    max_play_mm: float = Field(gt=0.0)


def bearing_problems(scene: Scene, i: int, max_play_mm: float) -> list[str]:
    b = scene.bearings[i]
    d = b.data
    k = scene.on_shaft(b)
    if k is None:
        return ["not on a shaft's axis"]
    shaft = scene.shafts[k][1]
    problems = []
    middle = (b.lo + b.hi) / 2
    if scene.all_inside(b.ring(middle, d["bore"] / 2 - OFF), [shaft]) is None:
        problems.append("its bore is not on a journal of its size")
    across = np.concatenate(
        [
            b.ring(t, d["outside"] / 2 + OFF)
            for t in np.linspace(b.lo + d["corner"], b.hi - d["corner"], 5)
        ]
    )
    if scene.all_inside(across, scene.custom) is None:
        problems.append("its outer ring is not in a bore of its diameter over its width")
    ends = [(b.lo, -1.0), (b.hi, 1.0)]
    against = [
        scene.all_inside(b.ring(t + s * OFF, d["bore"] / 2 + d["corner"] + 0.3), [shaft])
        is not None
        for t, s in ends
    ]
    if sum(against) != 1:
        problems.append("it is not against one shoulder of the shaft")
        return problems
    t, s = ends[against.index(False)]
    others = scene.everything_but(i)
    radii = np.linspace(d["bore"] / 2 + 0.5, (d["bore"] + d["outside"]) / 4 - OFF, 3)
    if scene.any_inside(
        np.concatenate([b.ring(t + s * off, r) for r in radii for off in (0.5, 1.0)]), others
    ):
        problems.append("something stands within 1 mm of the inner ring's outer face")
    behind = (d["housing_shoulder_max"] / 2 + d["outside"] / 2 - d["corner"]) / 2
    if scene.all_inside(b.ring(t + s * (max_play_mm + 0.1), behind), scene.custom) is None:
        problems.append("no housing shoulder behind the outer ring")
    return problems


class BearingsSeated(Verifier):
    @property
    def name(self) -> str:
        return "bearings_seated"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = SeatParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        scene = load_scene(candidate_step_path, hidden_dir, parsed)
        faulty: dict[str, JsonValue] = {}
        for i, b in scene.bearings.items():
            problems = bearing_problems(scene, i, parsed.max_play_mm)
            if problems:
                where = ", ".join(f"{v:.1f}" for v in b.at((b.lo + b.hi) / 2))
                faulty[f"{b.designation} at ({where})"] = "; ".join(problems)
        return CheckResult(
            name=self.name,
            passed=bool(scene.bearings) and not faulty,
            measured={"bearings": len(scene.bearings), "faulty": faulty},
            expected={"faulty": {}},
            details=f"{len(faulty)} bearing(s) at fault",
        )


class LocatedParams(SceneParams):
    play_mm: tuple[float, float]


class ShaftsLocated(Verifier):
    @property
    def name(self) -> str:
        return "shafts_located"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = LocatedParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        scene = load_scene(candidate_step_path, hidden_dir, parsed)
        play: dict[str, JsonValue] = {}
        ok = True
        for k, (spec, shaft) in enumerate(scene.shafts):
            group = [shaft, *(i for i, b in scene.bearings.items() if scene.on_shaft(b) == k)]
            rest = scene.everything_but(*group)
            total = sum(
                travel(scene, group, rest, tuple(s * v for v in spec.direction))
                for s in (1.0, -1.0)
            )  # type: ignore[misc]
            play[spec.name] = None if math.isinf(total) else round(total, 3)
            ok &= parsed.play_mm[0] - 0.005 <= total <= parsed.play_mm[1] + 0.005
        return CheckResult(
            name=self.name,
            passed=ok,
            measured={"axial_play_mm": play},
            expected={"play_mm": list(parsed.play_mm)},
        )


class LifeParams(SceneParams):
    life_hours: float = Field(gt=0.0)
    min_wall_mm: float = Field(gt=0.0)


def reactions(spec: ShaftSpec, at_a: float, at_b: float) -> tuple[float, float]:
    """Radial loads on two bearings at ``at_a`` and ``at_b`` along the axis: the shaft is
    a beam on two simple supports."""
    u = np.asarray(spec.direction) / np.linalg.norm(spec.direction)
    total, on_b = np.zeros(3), np.zeros(3)
    for f in spec.forces:
        across = np.asarray(f.force_n) - (np.asarray(f.force_n) @ u) * u
        total += across
        on_b += across * (f.at_mm - at_a) / (at_b - at_a)
    return float(np.linalg.norm(total - on_b)), float(np.linalg.norm(on_b))


class BearingsLast(Verifier):
    @property
    def name(self) -> str:
        return "bearings_last"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = LifeParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        scene = load_scene(candidate_step_path, hidden_dir, parsed)
        problems: list[str] = []
        lives: dict[str, JsonValue] = {}
        placed: list[tuple[int, Item, float]] = []  # shaft, bearing, middle along the shaft's axis
        for k, (spec, _) in enumerate(scene.shafts):
            u = np.asarray(spec.direction) / np.linalg.norm(spec.direction)
            on = sorted(
                (
                    (float((b.at((b.lo + b.hi) / 2) - np.asarray(spec.point)) @ u), b)
                    for b in scene.bearings.values()
                    if scene.on_shaft(b) == k
                ),
                key=lambda x: x[0],
            )
            if len(on) != 2:
                problems.append(f"the {spec.name} runs in {len(on)} bearings, not two")
                continue
            (za, _), (zb, _) = on
            if zb - za < 1e-6:
                problems.append(f"the two bearings of the {spec.name} are in one place")
                continue
            for (z, bearing), load in zip(on, reactions(spec, za, zb), strict=True):
                hours = (
                    1e6
                    * (bearing.data["dynamic_kn"] * 1000.0 / load) ** 3
                    / (60.0 * spec.speed_rpm)
                    if load > 0
                    else math.inf
                )
                lives[f"{spec.name} {bearing.designation} at {z:.1f}"] = {
                    "load_n": round(load, 1),
                    "life_h": round(min(hours, 1e12)),
                }
                if hours < parsed.life_hours:
                    problems.append(f"{bearing.designation} on the {spec.name} lasts {hours:.0f} h")
                placed.append((k, bearing, z))
        walls: list[float] = []
        for (k1, b1, z1), (k2, b2, z2) in combinations(placed, 2):
            if k1 == k2 or abs(z1 - z2) >= (b1.data["width"] + b2.data["width"]) / 2:
                continue
            u = b1.u
            rel = b2.p - b1.p
            wall = (
                float(np.linalg.norm(rel - (rel @ u) * u))
                - (b1.data["outside"] + b2.data["outside"]) / 2
            )
            walls.append(round(wall, 3))
            if wall < parsed.min_wall_mm - 1e-6:
                problems.append(
                    f"{wall:.2f} mm between the seats of {b1.designation} and {b2.designation}"
                )
        return CheckResult(
            name=self.name,
            passed=not problems,
            measured={"bearings": lives, "walls_mm": walls},  # type: ignore[dict-item]
            expected={"life_hours": parsed.life_hours, "min_wall_mm": parsed.min_wall_mm},
            details="; ".join(problems),
        )


def take_apart(scene: Scene, parts: list[int]) -> tuple[list[tuple[int, Vec3]], list[int]]:
    """Take the parts away one at a time, each along a straight line clear of those still
    there. Returns the order found and the parts left stuck. Taking a part away never
    blocks another, so trying the parts in any order finds an order if one exists."""
    left = sorted(parts, key=lambda i: scene.solids[i].volume)
    order: list[tuple[int, Vec3]] = []
    moved = True
    while left and moved:
        moved = False
        for i in list(left):
            rest = [j for j in left if j != i]
            way = next((d for d in AXES if math.isinf(travel(scene, [i], rest, d))), None)
            if way is not None:
                left.remove(i)
                order.append((i, way))
                moved = True
    return order, left


class GoesTogether(Verifier):
    @property
    def name(self) -> str:
        return "goes_together"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = SceneParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        scene = load_scene(candidate_step_path, hidden_dir, parsed)
        order, stuck = take_apart(scene, scene.everything_but(*scene.machine))
        held: list[JsonValue] = []
        for i, seal in scene.seals.items():
            k = scene.on_shaft(seal)
            middle = seal.at((seal.lo + seal.hi) / 2)
            out = (
                seal.u
                if k is None or (middle - np.asarray(scene.shafts[k][0].point)) @ seal.u > 0
                else -seal.u
            )
            if k is None or not math.isinf(travel(scene, [i], scene.everything_but(i), tuple(out))):  # type: ignore[arg-type]
                held.append(f"{seal.designation} at ({', '.join(f'{v:.1f}' for v in middle)})")
        return CheckResult(
            name=self.name,
            passed=not stuck and not held,
            measured={
                "taken_apart": len(order),
                "stuck": [[round(v, 1) for v in scene.solids[i].centre_of_mass] for i in stuck],  # type: ignore[dict-item]
                "seals_that_cannot_be_drawn": held,
            },
            expected={"stuck": [], "seals_that_cannot_be_drawn": []},
            details=f"{len(stuck)} part(s) cannot be taken out; {len(held)} seal(s) cannot be drawn outwards",
        )


class ClearParams(SceneParams):
    min_gap_mm: float = Field(gt=0.0)
    accepted_mm: float = Field(gt=0.0)  # a measured gap of this much passes


def running_gap(scene: Scene, k: int) -> float:
    """The smallest gap between the solid the shaft sweeps as it turns and anything that
    stands still, measured in the plane of (place along the axis, distance from the axis)."""
    spec, shaft = scene.shafts[k]
    u, p = np.asarray(spec.direction) / np.linalg.norm(spec.direction), np.asarray(spec.point)

    def polar(points: Array) -> tuple[Array, Array]:
        t = (points - p) @ u
        return t, np.linalg.norm(points - p - t[:, None] * u, axis=1)

    t, radius = polar(
        np.concatenate([scene.mesh(shaft).surface_points, scene.mesh(shaft).spread(GAP_SAMPLES)[0]])
    )
    edges = np.arange(t.min(), t.max() + PROFILE_MM, PROFILE_MM)
    centres = (edges[:-1] + edges[1:]) / 2
    which = np.clip(np.digitize(t, edges) - 1, 0, len(centres) - 1)
    reach = np.full(len(centres), np.nan)
    for b in np.unique(which):
        reach[b] = radius[which == b].max()
    known = ~np.isnan(reach)
    reach = np.interp(centres, centres[known], reach[known])
    still = [*scene.custom, *scene.machine, *scene.screws, *scene.plugs]
    worst = math.inf
    for i in still:
        ft, fr = polar(
            np.concatenate([scene.mesh(i).surface_points, scene.mesh(i).spread(GAP_SAMPLES)[0]])
        )
        near = (ft > edges[0] - 5) & (ft < edges[-1] + 5) & (fr < reach.max() + 5)
        ft, fr = ft[near], fr[near]
        for start in range(0, len(ft), 4000):
            along = np.maximum(
                np.abs(ft[start : start + 4000, None] - centres[None]) - PROFILE_MM / 2, 0.0
            )
            out = np.maximum(fr[start : start + 4000, None] - reach[None], 0.0)
            worst = min(worst, float(np.hypot(along, out).min()))
    return worst


class RunsClear(Verifier):
    @property
    def name(self) -> str:
        return "runs_clear"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = ClearParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        scene = load_scene(candidate_step_path, hidden_dir, parsed)
        gaps = {
            spec.name: round(running_gap(scene, k), 3) for k, (spec, _) in enumerate(scene.shafts)
        }
        return CheckResult(
            name=self.name,
            passed=min(gaps.values()) >= parsed.accepted_mm,
            measured={"gap_mm": gaps},  # type: ignore[dict-item]
            expected={"min_gap_mm": parsed.min_gap_mm, "accepted_mm": parsed.accepted_mm},
        )


class TightParams(SceneParams):
    from_points: tuple[Vec3, ...] = Field(min_length=1)
    rays: int = Field(default=20000, gt=0)


class OilTight(Verifier):
    @property
    def name(self) -> str:
        return "oil_tight"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = TightParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        scene = load_scene(candidate_step_path, hidden_dir, parsed)
        k = np.arange(parsed.rays) + 0.5
        polar, turn = np.arccos(1 - 2 * k / parsed.rays), math.pi * (1 + 5**0.5) * k
        directions = np.stack(
            [np.sin(polar) * np.cos(turn), np.sin(polar) * np.sin(turn), np.cos(polar)], axis=1
        )
        parts = sorted(scene.everything_but(*scene.machine), key=lambda i: -scene.solids[i].volume)
        meshes = [Mesh(scene.solids[i]) for i in parts]
        escaped = 0
        first: list[JsonValue] = []
        for origin in parsed.from_points:
            open_ = np.ones(parsed.rays, dtype=bool)
            for mesh in meshes:
                if not open_.any():
                    break
                reach, _ = mesh.first_hit(
                    np.tile(np.asarray(origin, dtype=float), (int(open_.sum()), 1)),
                    directions[open_],
                )
                open_[np.flatnonzero(open_)[np.isfinite(reach)]] = False
            escaped += int(open_.sum())
            first += [[round(float(v), 3) for v in d] for d in directions[open_][:3]]
        unsealed = []
        for k, (spec, shaft) in enumerate(scene.shafts):
            fitted = [
                seal
                for seal in scene.seals.values()
                if scene.on_shaft(seal) == k
                and all(
                    scene.all_inside(seal.ring(t, seal.data["shaft"] / 2 - OFF), [shaft])
                    is not None
                    and scene.all_inside(seal.ring(t, seal.data["bore"] / 2 + OFF), scene.custom)
                    is not None
                    for t in (seal.lo + 0.5, (seal.lo + seal.hi) / 2, seal.hi - 0.5)
                )
            ]
            if len(fitted) != 1:
                unsealed.append(spec.name)
        return CheckResult(
            name=self.name,
            passed=escaped == 0 and not unsealed,
            measured={
                "rays": parsed.rays * len(parsed.from_points),
                "escaped": escaped,
                "first_escaping_directions": first,
                "shafts_without_one_fitted_seal": unsealed,  # type: ignore[dict-item]
            },
            expected={"escaped": 0, "shafts_without_one_fitted_seal": []},
        )


class JointParams(SceneParams):
    max_from_screw_mm: float = Field(gt=0.0)
    max_slit_mm: float = Field(default=3.0, gt=0.02)  # faces this near and not touching make a slit
    max_slit_mm2: float = Field(default=1.0, ge=0.0)


class JointScrewed(Verifier):
    @property
    def name(self) -> str:
        return "joint_screwed"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = JointParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        scene = load_scene(candidate_step_path, hidden_dir, parsed)
        points = []
        slit = 0.0  # area over which the two stand apart by a little: a joint that is not closed
        for i, j in combinations(scene.custom, 2):
            for face_a, n_a, p_a in flat_faces(scene.solids[i].shape):
                for face_b, n_b, p_b in flat_faces(scene.solids[j].shape):
                    apart = float((p_b - p_a) @ n_a)
                    if float(n_a @ n_b) > -1 + 1e-6 or not -0.02 <= apart <= parsed.max_slit_mm:
                        continue
                    if apart > 0.02:
                        over = face_a.intersect(face_b.translate(cq.Vector(*(-apart * n_a))))
                        slit += sum(f.Area() for f in over.Faces())
                        continue
                    for shared in face_a.intersect(face_b).Faces():
                        vertices, triangles = shared.tessellate(0.5, 0.2)
                        if not triangles:
                            continue
                        corners = np.array([v.toTuple() for v in vertices])
                        tri = corners[np.asarray(triangles, dtype=int)]
                        mids = (tri[:, [0, 1, 2]] + tri[:, [1, 2, 0]]) / 2
                        points += [corners, tri.mean(axis=1), mids.reshape(-1, 3)]
        if not points or not scene.screws:
            return CheckResult(
                name=self.name,
                passed=False,
                measured={"joint_points": 0},
                expected={},
                details="no joint face or no screws",
            )
        on = np.concatenate(points)
        nearest = np.full(len(on), np.inf)
        for screw in scene.screws.values():
            rel = on - screw.p
            along = np.clip(rel @ screw.u, screw.lo, screw.hi)
            nearest = np.minimum(nearest, np.linalg.norm(rel - along[:, None] * screw.u, axis=1))
        worst = int(nearest.argmax())
        return CheckResult(
            name=self.name,
            passed=float(nearest.max()) <= parsed.max_from_screw_mm and slit <= parsed.max_slit_mm2,
            measured={
                "furthest_from_a_screw_mm": round(float(nearest.max()), 2),
                "at": [round(float(v), 1) for v in on[worst]],
                "slit_mm2": round(slit, 2),
            },
            expected={
                "max_from_screw_mm": parsed.max_from_screw_mm,
                "max_slit_mm2": parsed.max_slit_mm2,
            },
        )


class PlugParams(SceneParams):
    from_points: tuple[Vec3, ...] = Field(min_length=1)
    rays: int = Field(default=20000, gt=0)
    down: Vec3
    max_above_sump_mm: float = Field(ge=0.0)


def sump_height(scene: Scene, parsed: PlugParams, up: Array) -> float:
    """Height of the lowest point of a custom part that can be seen from the stated points."""
    k = np.arange(parsed.rays) + 0.5
    polar, turn = np.arccos(1 - 2 * k / parsed.rays), math.pi * (1 + 5**0.5) * k
    directions = np.stack(
        [np.sin(polar) * np.cos(turn), np.sin(polar) * np.sin(turn), np.cos(polar)], axis=1
    )
    custom = [Mesh(scene.solids[i]) for i in scene.custom]
    others = [Mesh(scene.solids[i]) for i in scene.everything_but(*scene.machine, *scene.custom)]
    lowest = math.inf
    directions = directions[
        directions @ up < 0
    ]  # the lowest point seen is below the point it is seen from
    for origin in parsed.from_points:
        start = np.tile(np.asarray(origin, dtype=float), (len(directions), 1))
        reach = np.min([mesh.first_hit(start, directions)[0] for mesh in custom], axis=0)
        height = (start + np.where(np.isfinite(reach), reach, 0.0)[:, None] * directions) @ up
        height[~np.isfinite(reach)] = np.inf
        # Lowest first; a ray counts only if no other part stands before the custom part.
        order = np.argsort(height)
        for first in range(0, len(directions), 64):
            rows = order[first : first + 64]
            rows = rows[np.isfinite(height[rows])]
            if not len(rows) or height[rows[0]] >= lowest:
                break
            before = (
                np.min(
                    [mesh.first_hit(start[rows], directions[rows])[0] for mesh in others], axis=0
                )
                if others
                else np.full(len(rows), np.inf)
            )
            clear = rows[before >= reach[rows]]
            if len(clear):
                lowest = min(lowest, float(height[clear].min()))
                break
    return lowest


class PlugsFitted(Verifier):
    @property
    def name(self) -> str:
        return "plugs_fitted"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = PlugParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        scene = load_scene(candidate_step_path, hidden_dir, parsed)
        up = -np.asarray(parsed.down, dtype=float) / np.linalg.norm(parsed.down)
        faulty: dict[str, JsonValue] = {}
        low_line: dict[
            int, float
        ] = {}  # height of the lowest line of each sound plug's hole at its inner end
        for i, plug in scene.plugs.items():
            d = plug.data
            under = plug.lo + d["thread_length"]
            problems = []
            holds = {
                scene.all_inside(plug.ring(t, d["thread"] / 2 + OFF, 6), scene.custom)
                for t in (plug.lo + 1.0, (plug.lo + under) / 2, under - 1.0)
            }
            part = holds.pop() if len(holds) == 1 else None
            if part is None:
                problems.append("its thread is not in one custom part over its length")
            elif (
                scene.all_inside(
                    plug.ring(under - OFF, (d["thread"] + d["collar"]) / 4), scene.custom
                )
                != part
            ):
                problems.append("its collar is not seated on the part it screws into")
            if scene.any_inside(
                np.array([plug.at(plug.lo - 0.5), plug.at(plug.lo - 3.0)]), scene.everything_but(i)
            ):
                problems.append("its hole is not open beyond its end")
            else:
                start = plug.at(plug.lo - 0.5)
                ways = [
                    start
                    + np.linspace(
                        0.0, 1.0, max(2, int(np.linalg.norm(np.asarray(q) - start) / 0.5))
                    )[:, None]
                    * (np.asarray(q, dtype=float) - start)
                    for q in parsed.from_points
                ]
                if all(scene.any_inside(way, scene.custom) for way in ways):
                    problems.append(
                        "no straight way from its hole to any of the oil-space points clear of the custom parts"
                    )
            if problems:
                faulty[
                    f"{plug.designation} at ({', '.join(f'{v:.1f}' for v in plug.at(under))})"
                ] = "; ".join(problems)
            else:
                level = math.sqrt(max(0.0, 1.0 - float(plug.u @ up) ** 2))
                low_line[i] = float(plug.at(plug.lo) @ up) - d["thread"] / 2 * level
        sump = sump_height(scene, parsed, up)
        shafts = max(float(np.asarray(spec.point) @ up) for spec, _ in scene.shafts)
        drains = [i for i, h in low_line.items() if h <= sump + parsed.max_above_sump_mm + 1e-6]
        fillers = [i for i, h in low_line.items() if h > shafts]
        pair = any(a != b for a in drains for b in fillers)
        return CheckResult(
            name=self.name,
            passed=not faulty and pair,
            measured={
                "plugs": len(scene.plugs),
                "faulty": faulty,
                "sump_height_mm": None if math.isinf(sump) else round(sump, 2),
                "hole_low_lines_mm": sorted(round(h, 2) for h in low_line.values()),  # type: ignore[dict-item]
                "drains": len(drains),
                "fillers": len(fillers),
            },
            expected={"faulty": {}, "max_above_sump_mm": parsed.max_above_sump_mm},
            details=""
            if pair
            else "no drain plug at the sump together with a filler plug above the shafts",
        )


class GivenParams(SceneParams):
    custom: tuple[int, int]  # fewest and most custom parts
    density_kg_m3: float = Field(gt=0.0)
    max_mass_kg: float = Field(gt=0.0)


class PartsGiven(Verifier):
    @property
    def name(self) -> str:
        return "parts_given"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = GivenParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        problems: list[str] = []
        measured: dict[str, JsonValue] = {}
        try:
            scene = load_scene(candidate_step_path, hidden_dir, parsed)
        except CandidateError as error:
            problems.append(str(error))
        else:
            custom = [scene.solids[i] for i in scene.custom]
            mass = sum(m.volume for m in custom) * parsed.density_kg_m3 * 1e-9
            measured |= {"custom": len(custom), "bearings": len(scene.bearings), "seals": len(scene.seals), "screws": len(scene.screws),
                         "plugs": len(scene.plugs), "custom_mass_kg": round(mass, 4)}  # fmt: skip
            if scene.missing_fixed:
                problems.append(
                    f"{scene.missing_fixed} of the given parts are missing, moved or altered"
                )
            if not parsed.custom[0] <= len(custom) <= parsed.custom[1]:
                problems.append(f"{len(custom)} solids are neither given parts nor catalogue parts")
            if any(not m.is_valid for m in custom):
                problems.append("a custom part is not a sound solid")
            if any(len(m.shape.Shells()) != 1 for m in custom):
                problems.append("a custom part has a closed cavity")
            if mass > parsed.max_mass_kg:
                problems.append(f"the custom parts weigh {mass:.3f} kg")
        return CheckResult(
            name=self.name,
            passed=not problems,
            measured=measured,
            expected={"custom": list(parsed.custom), "max_mass_kg": parsed.max_mass_kg},
            details="; ".join(problems),
        )


class SpaceParams(SceneParams):
    low: Vec3
    high: Vec3


class FitsSpace(Verifier):
    @property
    def name(self) -> str:
        return "fits_space"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = SpaceParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        scene = load_scene(candidate_step_path, hidden_dir, parsed)
        ours = scene.everything_but(*scene.machine, *(i for _, i in scene.shafts))
        low = [min(scene.solids[i].bounding_box.min[k] for i in ours) for k in range(3)]
        high = [max(scene.solids[i].bounding_box.max[k] for i in ours) for k in range(3)]
        inside = all(
            low[k] >= parsed.low[k] - 0.1 and high[k] <= parsed.high[k] + 0.1 for k in range(3)
        )
        return CheckResult(
            name=self.name,
            passed=inside,
            measured={"low": [round(v, 3) for v in low], "high": [round(v, 3) for v in high]},
            expected={"low": list(parsed.low), "high": list(parsed.high)},
        )


class BaseHole(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    point: Vec3  # on the base's top face, on the axis of a tapped hole
    up: Vec3  # along the axis, away from the base


class BaseParams(SceneParams):
    holes: tuple[BaseHole, ...] = Field(min_length=1)
    seat_radius_mm: float = Field(gt=0.0)
    thickness_mm: tuple[float, float]
    clearance_mm: float = Field(gt=0.0)
    head_mm: float = Field(gt=0.0)
    head_way_mm: float = Field(gt=0.0)
    way_length_mm: float = Field(gt=0.0)


class StandsOnBase(Verifier):
    @property
    def name(self) -> str:
        return "stands_on_base"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = BaseParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        scene = load_scene(candidate_step_path, hidden_dir, parsed)
        everything = scene.everything_but()
        faulty: dict[str, JsonValue] = {}
        feet: set[int | None] = set()
        thick: list[float] = []
        for hole in parsed.holes:
            axis = Item(
                "hole",
                {},
                scene.solids[0],
                np.asarray(hole.point, dtype=float),
                np.asarray(hole.up, dtype=float) / np.linalg.norm(hole.up),
                0.0,
                0.0,
            )
            problems = []
            foot = scene.all_inside(axis.ring(OFF, parsed.seat_radius_mm), scene.custom)
            feet.add(foot)
            if foot is None:
                problems.append("no custom part lies on the base round the hole")
            else:
                h = 0.0
                while (
                    h < 4 * parsed.thickness_mm[1]
                    and scene.all_inside(axis.ring(h + STATION_MM, parsed.seat_radius_mm), [foot])
                    == foot
                ):
                    h += STATION_MM
                thick.append(h)
                if not parsed.thickness_mm[0] - STATION_MM <= h <= parsed.thickness_mm[1]:
                    problems.append(f"the foot is {h:.2f} mm thick")
                if (
                    h
                    and scene.all_inside(
                        axis.ring(h, (parsed.clearance_mm + parsed.head_mm) / 4), [foot]
                    )
                    != foot
                ):
                    problems.append("nothing under the screw's head")
                hole_way = SolidModel.cylinder(
                    tuple(axis.at(0.01)),
                    tuple(axis.u),
                    parsed.clearance_mm / 2 - 0.01,
                    max(h, STATION_MM),
                )  # type: ignore[arg-type]
                if any(
                    hole_way.boxes_overlap(scene.solids[j])
                    and hole_way.common_volume(scene.solids[j]) > OVERLAP_MM3
                    for j in everything
                ):
                    problems.append("no clearance hole through the foot")
                head_way = SolidModel.cylinder(
                    tuple(axis.at(h + STATION_MM + 0.01)),
                    tuple(axis.u),
                    parsed.head_way_mm / 2 - 0.01,
                    parsed.way_length_mm,
                )  # type: ignore[arg-type]
                if any(
                    head_way.boxes_overlap(scene.solids[j])
                    and head_way.common_volume(scene.solids[j]) > OVERLAP_MM3
                    for j in everything
                ):
                    problems.append("no room for the screw's head and the key above the foot")
            if problems:
                faulty[f"hole at ({', '.join(f'{v:.1f}' for v in hole.point)})"] = "; ".join(
                    problems
                )
        if not faulty and len(feet) != 1:
            faulty["feet"] = "the feet belong to more than one custom part"
        return CheckResult(
            name=self.name,
            passed=not faulty,
            measured={"faulty": faulty, "foot_thickness_mm": thick},  # type: ignore[dict-item]
            expected={"faulty": {}, "thickness_mm": list(parsed.thickness_mm)},
        )


class WallParams(SceneParams):
    min_wall_mm: float = Field(gt=0.0)
    spacing_mm: float = Field(default=1.5, gt=0.0)
    max_thin_points: int = Field(default=3, ge=0)  # a stray point or two is not a wall


def thin_places(
    model: SolidModel, min_wall_mm: float, spacing_mm: float
) -> tuple[int, float, list[float]]:
    """Points on the flat faces from which the way square into the material comes out
    again sooner than ``min_wall_mm``: how many, the least thickness, and where it is."""
    surface = Surface(model)
    rng = np.random.default_rng(SEED)
    by_way: dict[tuple[float, float, float], list[Array]] = {}
    for face, normal, _ in flat_faces(model.shape):
        vertices, triangles = face.tessellate(0.1, 0.3)
        if not triangles:
            continue
        tri = np.array([v.toTuple() for v in vertices])[np.asarray(triangles, dtype=int)]
        areas = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
        if areas.sum() < 1e-9:
            continue
        count = int(min(20000, max(8, areas.sum() / spacing_mm**2)))
        index = rng.choice(len(tri), size=count, p=areas / areas.sum())
        w = rng.dirichlet((1.0, 1.0, 1.0), count)
        points = np.einsum("nk,nkj->nj", w, tri[index])
        way = tuple(round(float(-v), 6) for v in normal)
        by_way.setdefault(way, []).append(points - 0.01 * normal)  # type: ignore[arg-type]
    thin, least, where = 0, math.inf, [0.0, 0.0, 0.0]
    for way, groups in by_way.items():
        origins = np.concatenate(groups)
        through = hits(surface, origins, np.asarray(way), entering=False) + 0.01
        thin += int((through < min_wall_mm - 0.02).sum())
        if float(through.min()) < least:
            least, where = (
                float(through.min()),
                [round(float(v), 2) for v in origins[int(through.argmin())]],
            )
    # Curved faces: each point has its own way in, so the rays are cast one by one.
    target = Mesh.__new__(Mesh)
    target.corners, target.normals, target.areas = surface.corners, surface.normals, surface.areas
    points, ways = [], []
    for face in model.shape.Faces():
        if face.geomType() == "PLANE":
            continue
        vertices, triangles = face.tessellate(MESH_MM, MESH_RAD)
        if not triangles:
            continue
        tri = np.array([v.toTuple() for v in vertices])[np.asarray(triangles, dtype=int)]
        areas = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
        if areas.sum() < 1e-9:
            continue
        count = int(min(6000, max(8, areas.sum() / (CURVED_SPACING * spacing_mm) ** 2)))
        index = rng.choice(len(tri), size=count, p=areas / areas.sum())
        w = rng.dirichlet((1.0, 1.0, 1.0), count)
        for p in np.einsum("nk,nkj->nj", w, tri[index]):
            normal = np.array(face.normalAt(cq.Vector(*p)).toTuple())
            points.append(p - CURVED_INSET * normal)
            ways.append(-normal)
    if points:
        origins, directions = np.array(points), np.array(ways)
        through = target.first_hit(origins, directions)[0] + CURVED_INSET
        thin += int((through < min_wall_mm - 0.02).sum())
        if float(through.min()) < least:
            least, where = (
                float(through.min()),
                [round(float(v), 2) for v in origins[int(through.argmin())]],
            )
    return thin, least, where


class WallsThickEnough(Verifier):
    @property
    def name(self) -> str:
        return "walls_thick_enough"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = WallParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        scene = load_scene(candidate_step_path, hidden_dir, parsed)
        thin, least, where = 0, math.inf, [0.0, 0.0, 0.0]
        for i in scene.custom:
            n, t, at = thin_places(scene.solids[i], parsed.min_wall_mm, parsed.spacing_mm)
            thin += n
            if t < least:
                least, where = t, at
        return CheckResult(
            name=self.name,
            passed=thin <= parsed.max_thin_points,
            measured={
                "thin_points": thin,
                "thinnest_mm": None if math.isinf(least) else round(least, 3),
                "at": where,
            },  # type: ignore[dict-item]
            expected={"min_wall_mm": parsed.min_wall_mm, "max_thin_points": parsed.max_thin_points},
        )


VERIFIERS = [
    PartsAsSupplied(),
    ScrewsWork(),
    BearingsSeated(),
    ShaftsLocated(),
    BearingsLast(),
    GoesTogether(),
    RunsClear(),
    OilTight(),
    JointScrewed(),
    PlugsFitted(),
    PartsGiven(),
    FitsSpace(),
    StandsOnBase(),
    WallsThickEnough(),
]
