"""How far a part gives under load: a linear-elastic analysis on a grid of cubes.

The part is sampled at points on a regular lattice, ``samples_per_cell`` to the side of
a grid cell. A sample carries load only if it lies in a ball of material
``min_member_mm`` across, so a member thinner than that adds mass and no stiffness.
Each grid cell is one eight-node brick whose stiffness is that of the material times the
share of its samples that carry load: a wall that does not line up with the grid is as
stiff, on average, as its real thickness makes it.

The result does not depend on how the part was modelled. It does depend, by a few
percent, on the size and position of the grid: a task can let the agent analyse on one
grid and grade on another, so that only a part with real margin passes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator
from scipy import ndimage, sparse
from scipy.sparse.linalg import LinearOperator, cg

from frontiercad.geometry.model import SolidModel, Vec3
from frontiercad.verifiers.base import CheckResult, Verifier

MAX_CELLS = 400_000
MAX_SAMPLES = 30_000_000
MIN_CELL_FILL = 0.05  # a cell with less load-bearing material than this is left out
MESH_TOLERANCE_MM = 0.02
# Rays are cast a hair off the cell centres, so that none runs along a face or an edge
# of a part whose faces sit on round coordinates.
RAY_OFFSET_MM = (1.234567e-5, 2.718281e-5)
SOLVER_TOLERANCE = 1e-9
SOLVER_MAX_ITERATIONS = 50_000
CONE_SAMPLES = 180

Cells = NDArray[np.bool_]


class Box(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    min: Vec3
    max: Vec3


class Load(BaseModel):
    """A force shared equally by the load-bearing grid nodes inside ``region``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    region: Box
    force_n: Vec3


class LoadCase(BaseModel):
    """Loads that act together, and how far the loaded region may move.

    With ``cone_deg`` above zero the case has one load, whose force may point anywhere
    within that angle of ``force_n``; the deflection reported is the worst over the cone.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    loads: tuple[Load, ...] = Field(min_length=1)
    max_deflection_mm: float = Field(gt=0.0)
    cone_deg: float = Field(default=0.0, ge=0.0, le=60.0)

    @model_validator(mode="after")
    def _a_cone_has_one_load(self) -> LoadCase:
        if self.cone_deg > 0.0 and len(self.loads) != 1:
            raise ValueError("a load case with cone_deg has exactly one load")
        return self


class LoadSetup(BaseModel):
    """The grid, the material, where the part is held, and the load cases.

    The grid has ``cells`` cubes of side ``cell_mm`` from ``origin``. Material outside
    the grid is not seen by the analysis. Grid nodes of load-bearing cells inside a box
    of ``supports`` are held fixed. ``max_mass_kg`` limits the mass of the part itself
    (volume times density); ``best_known_mass_kg`` is what the mass is compared with.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    origin: Vec3
    cells: tuple[int, int, int]
    cell_mm: float = Field(gt=0.0)
    samples_per_cell: int = Field(default=3, ge=1, le=6)
    min_member_mm: float = Field(gt=0.0)
    youngs_modulus_mpa: float = Field(gt=0.0)
    poisson_ratio: float = Field(ge=0.0, lt=0.5)
    density_kg_per_m3: float = Field(gt=0.0)
    max_mass_kg: float | None = Field(default=None, gt=0.0)
    best_known_mass_kg: float | None = Field(default=None, gt=0.0)
    supports: tuple[Box, ...] = Field(min_length=1)
    load_cases: tuple[LoadCase, ...] = Field(min_length=1)

    @property
    def member_ball_radius(self) -> float:
        """Radius, in samples, of the ball a load-bearing sample must lie in. Half a
        sample short of the rule, so that a member of exactly ``min_member_mm`` carries
        load however it lies in the grid: lenient by up to a sample, never strict."""
        spacing = self.cell_mm / self.samples_per_cell
        return max(0.0, (self.min_member_mm - spacing) / 2 / spacing)


class CaseResult(BaseModel):
    """``deflection_mm`` is the largest displacement, over the loads of the case, of the
    average position of a load's nodes; over the cone of directions too when the case
    has one, and ``worst_direction`` is then where in the cone it happens. ``None``
    when the case could not be carried."""

    model_config = ConfigDict(frozen=True)

    name: str
    deflection_mm: float | None
    max_deflection_mm: float
    passed: bool
    worst_direction: Vec3 | None = None
    problem: str = ""


class LoadAnalysis(BaseModel):
    """``mass_kg`` is the mass of the part itself, ``sampled_mass_kg`` that of its
    samples, and ``load_bearing_fraction`` the share of the samples that carry load."""

    model_config = ConfigDict(frozen=True)

    mass_kg: float
    sampled_mass_kg: float
    load_bearing_fraction: float
    cases: tuple[CaseResult, ...]

    def passed(self, max_mass_kg: float | None) -> bool:
        light = max_mass_kg is None or self.mass_kg <= max_mass_kg
        return light and all(case.passed for case in self.cases)


def material_cells(
    model: SolidModel, origin: Vec3, cells: tuple[int, int, int], size: float
) -> Cells:
    """Which grid cells have their centre inside the part."""
    if math.prod(cells) > MAX_SAMPLES:
        raise ValueError(f"the grid has more than {MAX_SAMPLES} sample points")
    vertices, faces = model.triangles(MESH_TOLERANCE_MM, 0.1)
    points = np.asarray(vertices, dtype=float) - np.asarray(origin)
    corners = points[np.asarray(faces, dtype=int)]  # triangle, corner, xyz
    nx, ny, nz = cells
    ox, oy = RAY_OFFSET_MM
    flips = np.zeros((nx, ny, nz + 1), dtype=np.int32)
    for a, b, c in corners:
        low, high = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
        i0, i1 = _centres_between(low[0] - ox, high[0] - ox, size, nx)
        j0, j1 = _centres_between(low[1] - oy, high[1] - oy, size, ny)
        area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if i0 >= i1 or j0 >= j1 or area == 0.0:
            continue
        x = (np.arange(i0, i1) + 0.5) * size + ox
        y = (np.arange(j0, j1) + 0.5) * size + oy
        px, py = np.meshgrid(x, y, indexing="ij")
        wb = ((px - a[0]) * (c[1] - a[1]) - (py - a[1]) * (c[0] - a[0])) / area
        wc = ((b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0])) / area
        hit = (wb >= 0.0) & (wc >= 0.0) & (wb + wc <= 1.0)
        if not hit.any():
            continue
        z = a[2] + wb[hit] * (b[2] - a[2]) + wc[hit] * (c[2] - a[2])
        # A crossing at height z turns every cell whose centre is above it inside out.
        first = np.clip(np.floor(z / size - 0.5).astype(int) + 1, 0, nz)
        ii, jj = np.nonzero(hit)
        np.add.at(flips, (ii + i0, jj + j0, first), 1)
    return (np.cumsum(flips, axis=2)[:, :, :nz] % 2).astype(bool)


def _centres_between(low: float, high: float, size: float, count: int) -> tuple[int, int]:
    """The range of cell indices whose centres lie in ``[low, high]``."""
    first = max(0, math.ceil(low / size - 0.5))
    last = min(count - 1, math.floor(high / size - 0.5))
    return first, last + 1


def load_bearing_cells(material: Cells, ball_radius: float) -> Cells:
    """The cells that lie in a ball of material of ``ball_radius`` cells round a cell."""
    reach = math.floor(ball_radius + 1e-9)
    offsets = np.arange(-reach, reach + 1)
    x, y, z = np.meshgrid(offsets, offsets, offsets, indexing="ij")
    ball = x**2 + y**2 + z**2 <= ball_radius**2 + 1e-9
    return ndimage.binary_opening(material, structure=ball)


def analyse(model: SolidModel, setup: LoadSetup) -> LoadAnalysis:
    if math.prod(setup.cells) > MAX_CELLS:
        raise ValueError(f"the grid has more than {MAX_CELLS} cells")
    per_cell = setup.samples_per_cell
    spacing = setup.cell_mm / per_cell
    samples = material_cells(model, setup.origin, tuple(n * per_cell for n in setup.cells), spacing)
    carrying = load_bearing_cells(samples, setup.member_ball_radius)
    nx, ny, nz = setup.cells
    fill = carrying.reshape(nx, per_cell, ny, per_cell, nz, per_cell).mean(axis=(1, 3, 5))
    grid = _Grid(setup)
    held = grid.nodes_in(setup.supports)
    bearing = _held_parts(fill >= MIN_CELL_FILL, grid, held)
    if bearing.any():
        solver = _Solver(bearing, fill, grid, held, setup)
        cases = tuple(_case_result(case, solver) for case in setup.load_cases)
    else:
        cases = tuple(
            _failed(case, "no load-bearing material reaches a support") for case in setup.load_cases
        )
    sampled = int(samples.sum())
    return LoadAnalysis(
        mass_kg=model.volume / 1e9 * setup.density_kg_per_m3,
        sampled_mass_kg=sampled * spacing**3 / 1e9 * setup.density_kg_per_m3,
        load_bearing_fraction=float(carrying.sum()) / sampled if sampled else 0.0,
        cases=cases,
    )


def _failed(case: LoadCase, problem: str) -> CaseResult:
    return CaseResult(
        name=case.name,
        deflection_mm=None,
        max_deflection_mm=case.max_deflection_mm,
        passed=False,
        problem=problem,
    )


class _Grid:
    """Node numbering of the grid: x runs fastest."""

    def __init__(self, setup: LoadSetup) -> None:
        self.cells = setup.cells
        self.size = setup.cell_mm
        self.origin = np.asarray(setup.origin)
        self.shape = tuple(n + 1 for n in setup.cells)

    def nodes_in(self, boxes: tuple[Box, ...]) -> NDArray[np.bool_]:
        """Mask over the nodes: inside any of the boxes, faces included."""
        axes = [self.origin[i] + np.arange(self.shape[i]) * self.size for i in range(3)]
        inside = np.zeros(self.shape, dtype=bool)
        eps = 1e-6
        for box in boxes:
            along = [
                (axes[i] >= box.min[i] - eps) & (axes[i] <= box.max[i] + eps) for i in range(3)
            ]
            inside |= along[0][:, None, None] & along[1][None, :, None] & along[2][None, None, :]
        return inside

    def cell_nodes(self, cells: Cells) -> NDArray[np.int64]:
        """Node numbers of the eight corners of each given cell: ``(cell, corner)``."""
        i, j, k = np.nonzero(cells)
        sx, sy = self.shape[0], self.shape[0] * self.shape[1]
        base = i + sx * j + sy * k
        offsets = np.array([cx + sx * cy + sy * cz for cx, cy, cz in _CORNERS])
        return base[:, None] + offsets[None, :]

    def touched(self, cells: Cells) -> NDArray[np.bool_]:
        """Mask over the nodes: a corner of at least one of the cells."""
        mask = np.zeros(math.prod(self.shape), dtype=bool)
        mask[self.cell_nodes(cells).ravel()] = True
        return mask.reshape(self.shape, order="F")


_CORNERS = [(cx, cy, cz) for cz in (0, 1) for cy in (0, 1) for cx in (0, 1)]


def _held_parts(bearing: Cells, grid: _Grid, held: NDArray[np.bool_]) -> Cells:
    """Drop every face-connected piece of the load-bearing cells that touches no support."""
    labels, count = ndimage.label(bearing)
    keep = np.zeros_like(bearing)
    for label in range(1, count + 1):
        piece = labels == label
        if (grid.touched(piece) & held).any():
            keep |= piece
    return keep


@lru_cache(maxsize=4)
def _brick_stiffness(poisson: float) -> NDArray[np.float64]:
    """Stiffness of a unit cube of unit modulus; degrees of freedom ordered node by node.

    A plain eight-node brick is far too stiff in bending when only a cell or two spans a
    wall. This one carries nine extra bending shapes inside it (a bubble along each axis
    for each displacement), which are solved out again, so that a wall one cell thick
    bends as it should. The corners are all another cell sees.
    """
    lam = poisson / ((1 + poisson) * (1 - 2 * poisson))
    mu = 1 / (2 * (1 + poisson))
    elastic = np.zeros((6, 6))
    elastic[:3, :3] = lam
    elastic[np.arange(3), np.arange(3)] += 2 * mu
    elastic[np.arange(3, 6), np.arange(3, 6)] = mu

    def strain_rows(gradients: list[tuple[float, float, float]]) -> NDArray[np.float64]:
        """Strain from displacement shapes whose gradients are given, three columns each."""
        rows = np.zeros((6, 3 * len(gradients)))
        for index, (dx, dy, dz) in enumerate(gradients):
            col = 3 * index
            rows[0, col], rows[1, col + 1], rows[2, col + 2] = dx, dy, dz
            rows[3, col], rows[3, col + 1] = dy, dx
            rows[4, col + 1], rows[4, col + 2] = dz, dy
            rows[5, col], rows[5, col + 2] = dz, dx
        return rows

    corners = np.zeros((24, 24))
    mixed = np.zeros((24, 9))
    inner = np.zeros((9, 9))
    gauss = (0.5 - 0.5 / math.sqrt(3), 0.5 + 0.5 / math.sqrt(3))
    for x in gauss:
        for y in gauss:
            for z in gauss:
                gradients = []
                for corner in _CORNERS:
                    along = [p if c else 1 - p for p, c in zip((x, y, z), corner, strict=True)]
                    sign = [1.0 if c else -1.0 for c in corner]
                    gradients.append(
                        (
                            sign[0] * along[1] * along[2],
                            sign[1] * along[0] * along[2],
                            sign[2] * along[0] * along[1],
                        )
                    )
                nodal = strain_rows(gradients)
                # The bubble 1 - (2p - 1)^2 along each axis has gradient -4 (2p - 1) there.
                bubbles = strain_rows(
                    [
                        (-4 * (2 * x - 1), 0.0, 0.0),
                        (0.0, -4 * (2 * y - 1), 0.0),
                        (0.0, 0.0, -4 * (2 * z - 1)),
                    ]
                )
                corners += nodal.T @ elastic @ nodal / 8.0
                mixed += nodal.T @ elastic @ bubbles / 8.0
                inner += bubbles.T @ elastic @ bubbles / 8.0
    return corners - mixed @ np.linalg.solve(inner, mixed.T)


class _UnheldError(Exception):
    """The supports do not stop the part moving as a whole."""


class _Solver:
    """The stiffness of the load-bearing cells, each scaled by how full it is, and the
    response to loads on it."""

    def __init__(
        self,
        bearing: Cells,
        fill: NDArray[np.float64],
        grid: _Grid,
        held: NDArray[np.bool_],
        setup: LoadSetup,
    ) -> None:
        nodes = grid.cell_nodes(bearing)
        dofs = (3 * nodes[:, :, None] + np.arange(3)[None, None, :]).reshape(len(nodes), 24)
        brick = _brick_stiffness(setup.poisson_ratio) * setup.youngs_modulus_mpa * grid.size
        self._total = 3 * math.prod(grid.shape)
        stiffness = sparse.coo_matrix(
            (
                (brick.ravel()[None, :] * fill[np.nonzero(bearing)][:, None]).ravel(),
                (np.repeat(dofs, 24, axis=1).ravel(), np.tile(dofs, (1, 24)).ravel()),
            ),
            shape=(self._total, self._total),
        ).tocsr()
        self._grid = grid
        self._used = grid.touched(bearing).ravel(order="F")
        self._free = np.nonzero(np.repeat(self._used & ~held.ravel(order="F"), 3))[0]
        self._reduced = stiffness[self._free][:, self._free].tocsr()
        diagonal = self._reduced.diagonal()
        self._jacobi = LinearOperator(self._reduced.shape, matvec=lambda v: v / diagonal)
        self._unit_responses: dict[Box, NDArray[np.float64]] = {}

    def patch(self, region: Box) -> NDArray[np.int64]:
        """The load-bearing nodes inside ``region``."""
        return np.nonzero(self._grid.nodes_in((region,)).ravel(order="F") & self._used)[0]

    def displacements(self, loads: list[tuple[NDArray[np.int64], Vec3]]) -> NDArray[np.float64]:
        """Displacement of every degree of freedom under forces shared over node patches."""
        force = np.zeros(self._total)
        for patch, force_n in loads:
            for axis in range(3):
                force[3 * patch + axis] += force_n[axis] / len(patch)
        solution, info = cg(
            self._reduced,
            force[self._free],
            rtol=SOLVER_TOLERANCE,
            maxiter=SOLVER_MAX_ITERATIONS,
            M=self._jacobi,
        )
        if info != 0 or not np.isfinite(solution).all():
            raise _UnheldError
        moved = np.zeros(self._total)
        moved[self._free] = solution
        return moved

    def unit_response(self, region: Box) -> NDArray[np.float64]:
        """Column ``j``: the mean movement of the patch of ``region`` under 1 N along axis ``j``."""
        if region not in self._unit_responses:
            patch = self.patch(region)
            response = np.zeros((3, 3))
            for axis in range(3):
                unit = tuple(1.0 if a == axis else 0.0 for a in range(3))
                response[:, axis] = _mean_move(self.displacements([(patch, unit)]), patch)
            self._unit_responses[region] = response
        return self._unit_responses[region]


def _mean_move(moved: NDArray[np.float64], patch: NDArray[np.int64]) -> NDArray[np.float64]:
    return np.array([moved[3 * patch + axis].mean() for axis in range(3)])


def _case_result(case: LoadCase, solver: _Solver) -> CaseResult:
    patches = [solver.patch(load.region) for load in case.loads]
    if any(len(patch) == 0 for patch in patches):
        return _failed(case, "no load-bearing material in a load region")
    worst: Vec3 | None = None
    try:
        if case.cone_deg > 0.0:
            force = np.asarray(case.loads[0].force_n)
            response = solver.unit_response(case.loads[0].region)
            directions = _cone_directions(force / np.linalg.norm(force), case.cone_deg, response)
            moves = np.linalg.norm(directions @ response.T, axis=1) * np.linalg.norm(force)
            deflection = float(moves.max())
            worst = tuple(float(v) for v in directions[int(moves.argmax())])
        else:
            loads = [(p, load.force_n) for p, load in zip(patches, case.loads, strict=True)]
            moved = solver.displacements(loads)
            deflection = max(float(np.linalg.norm(_mean_move(moved, p))) for p in patches)
    except _UnheldError:
        return _failed(case, "the part is not held firmly by its supports")
    return CaseResult(
        name=case.name,
        deflection_mm=deflection,
        max_deflection_mm=case.max_deflection_mm,
        passed=deflection <= case.max_deflection_mm,
        worst_direction=worst,
    )


def _cone_directions(
    axis: NDArray[np.float64], cone_deg: float, response: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Unit vectors among which the largest movement over the cone is found: the axis,
    the rim of the cone, and the stiffness-wise worst direction when it is inside."""
    helper = np.eye(3)[int(np.argmin(np.abs(axis)))]
    first = np.cross(axis, helper)
    first /= np.linalg.norm(first)
    second = np.cross(axis, first)
    half = math.radians(cone_deg)
    turns = np.linspace(0.0, 2 * math.pi, CONE_SAMPLES, endpoint=False)
    rim = math.cos(half) * axis[None, :] + math.sin(half) * (
        np.cos(turns)[:, None] * first[None, :] + np.sin(turns)[:, None] * second[None, :]
    )
    candidates = [axis[None, :], rim]
    softest = np.linalg.eigh(response.T @ response)[1][:, -1]
    softest = softest if softest @ axis >= 0.0 else -softest
    if softest @ axis >= math.cos(half):
        candidates.append(softest[None, :])
    return np.concatenate(candidates)


class CarriesLoads(Verifier):
    """Passes when, in the grid analysis that the parameters set up (a ``LoadSetup``),
    the loaded region moves at most ``max_deflection_mm`` in every load case and the
    part weighs at most ``max_mass_kg``. Reports ``best_known_mass_kg`` divided by the
    mass as ``mass_ratio``: the objective, for a part that passes.

    Material outside the grid is not seen by the analysis: pair this check with a
    ``no_interference`` volume that forbids it.
    """

    @property
    def name(self) -> str:
        return "carries_loads_grid"

    def run(
        self,
        candidate_step_path: Path,
        hidden_dir: Path,
        params: Mapping[str, JsonValue],
    ) -> CheckResult:
        setup = LoadSetup.model_validate(params)
        analysis = analyse(self.load_candidate(candidate_step_path), setup)
        return CheckResult(
            name=self.name,
            passed=analysis.passed(setup.max_mass_kg),
            measured={
                **analysis.model_dump(mode="json"),
                "mass_ratio": None
                if setup.best_known_mass_kg is None
                else setup.best_known_mass_kg / analysis.mass_kg,
            },
            expected={
                "max_mass_kg": setup.max_mass_kg,
                "max_deflection_mm": {c.name: c.max_deflection_mm for c in setup.load_cases},
            },
        )


VERIFIERS = [CarriesLoads()]
