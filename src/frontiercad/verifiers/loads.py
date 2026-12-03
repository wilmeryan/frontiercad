"""CarriesLoads: held at its supports, the part gives no more than allowed under load.

A linear-elastic analysis of the candidate itself. gmsh meshes the STEP file with
ten-node tetrahedra, so a thin wall is as stiff as its real thickness makes it, and
CalculiX solves one static step per load case. Supports and loads are axis-aligned
boxes: every mesh node inside a support box is fixed, and a load's force is shared
equally by the nodes inside its box. The deflection of a load is the length of the
mean displacement of its nodes.

Stiffness alone lets through a part that would not stand, so two more things can be
asked for. Stress: the von Mises stress that all but ``STRESS_EXEMPT_FRACTION`` of the
part's volume stays under, which leaves out the peaks at the fixed and the loaded nodes
and still sees an overloaded member. Buckling: the factor by which a case's loads would
have to grow before the part buckles, from a linear buckling step of its own.

Lengths are millimetres, forces newtons, and moduli and stresses megapascals.
"""

from __future__ import annotations

import multiprocessing
import subprocess
import tempfile
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path

import gmsh
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from frontiercad.geometry.model import Vec3
from frontiercad.verifiers.base import CandidateError, CheckResult, Verifier

MM3_PER_M3 = 1e9
SOLVER = "ccx"
SOLVER_TIMEOUT_S = 3600
JOB = "loads"
BOX_SLACK_MM = 1e-6
ITERATIVE_ABOVE_NODES = 60_000
STRESS_EXEMPT_FRACTION = 0.01
BUCKLING_MODES = 2
# CalculiX numbers a ten-node tetrahedron's last two mid-edge nodes the other way round
# from gmsh.
GMSH_TO_CALCULIX = [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]


class Box(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    min: Vec3
    max: Vec3


class Load(BaseModel):
    """A force shared equally by the mesh nodes inside ``region``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    region: Box
    force_n: Vec3


class LoadCase(BaseModel):
    """Loads that act together, and how far any of the loaded regions may move."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    loads: tuple[Load, ...] = Field(min_length=1)
    max_deflection_mm: float = Field(gt=0.0)


class CarriesLoadsParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    youngs_modulus_mpa: float = Field(gt=0.0)
    poisson_ratio: float = Field(ge=0.0, lt=0.5)
    density_kg_per_m3: float = Field(gt=0.0)
    mesh_size_mm: float = Field(gt=0.0)
    supports: tuple[Box, ...] = Field(min_length=1)
    load_cases: tuple[LoadCase, ...] = Field(min_length=1)
    max_mass_kg: float | None = Field(default=None, gt=0.0)
    max_stress_mpa: float | None = Field(default=None, gt=0.0)
    min_buckling_factor: float | None = Field(default=None, gt=0.0)


@dataclass(frozen=True)
class Mesh:
    nodes: NDArray[np.float64]  # (n, 3)
    tets: NDArray[np.int64]  # (m, 10) rows of node indices, in gmsh's order

    def inside(self, box: Box) -> NDArray[np.bool_]:
        low = np.asarray(box.min) - BOX_SLACK_MM
        high = np.asarray(box.max) + BOX_SLACK_MM
        return np.all((self.nodes >= low) & (self.nodes <= high), axis=1)


def _mesh(path: Path, size_mm: float) -> Mesh:
    """Mesh the solid in ``path`` with ten-node tetrahedra about ``size_mm`` across."""
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.occ.importShapes(str(path))
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", size_mm)
        gmsh.option.setNumber("Mesh.MeshSizeMin", size_mm / 4)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 8)
        gmsh.option.setNumber("Mesh.ElementOrder", 2)
        # Mid-edge nodes stay on straight edges. Curving them to the surface needs gmsh's
        # high-order optimiser, which aborts the whole process on some parts.
        gmsh.option.setNumber("Mesh.SecondOrderLinear", 1)
        gmsh.option.setNumber("Mesh.HighOrderOptimize", 0)
        gmsh.option.setNumber("Mesh.Algorithm3D", 10)
        gmsh.model.mesh.generate(3)
        tags, coords, _ = gmsh.model.mesh.getNodes()
        _, _, connectivity = gmsh.model.mesh.getElements(3)
    except Exception as exc:  # gmsh raises nothing narrower
        raise CandidateError(f"the part could not be meshed: {exc}") from exc
    finally:
        gmsh.finalize()
    if not connectivity:
        raise CandidateError("the part has no volume to mesh")
    index = np.full(int(tags.max()) + 1, -1, dtype=np.int64)
    index[tags.astype(np.int64)] = np.arange(len(tags))
    tets = index[np.concatenate(connectivity).astype(np.int64)].reshape(-1, 10)
    used = np.unique(tets)
    renumber = np.full(len(tags), -1, dtype=np.int64)
    renumber[used] = np.arange(len(used))
    return Mesh(nodes=coords.reshape(-1, 3)[used], tets=renumber[tets])


def mesh_step(path: Path, size_mm: float) -> Mesh:
    """Mesh the part in a process of its own: on some shapes gmsh does not raise, it
    crashes, and that must fail the part and not the grader."""
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        try:
            return pool.submit(_mesh, path, size_mm).result()
        except BrokenProcessPool as exc:
            raise CandidateError("the part could not be meshed: the mesher crashed") from exc


def _number(value: float) -> str:
    """A number CalculiX can read: it takes no more than 20 characters to a field."""
    return f"{value:.12e}"


def _id_lines(indices: NDArray[np.int64]) -> str:
    """Node indices as CalculiX ids (which start at one), a few to a line."""
    ids = [str(i + 1) for i in indices]
    return "\n".join(", ".join(ids[i : i + 12]) for i in range(0, len(ids), 12))


def _model_lines(
    mesh: Mesh,
    params: CarriesLoadsParams,
    held: NDArray[np.bool_],
    patches: Mapping[str, NDArray[np.bool_]],
) -> list[str]:
    """The mesh, the node sets, the supports and the material."""
    lines = ["*NODE"]
    lines += [
        f"{i + 1}, {_number(x)}, {_number(y)}, {_number(z)}"
        for i, (x, y, z) in enumerate(mesh.nodes.tolist())
    ]
    lines.append("*ELEMENT, TYPE=C3D10, ELSET=PART")
    for i, row in enumerate((mesh.tets[:, GMSH_TO_CALCULIX] + 1).tolist()):
        lines.append(f"{i + 1}, " + ", ".join(map(str, row)))
    lines += ["*NSET, NSET=HELD", _id_lines(np.flatnonzero(held))]
    for name, patch in patches.items():
        lines += [f"*NSET, NSET={name}", _id_lines(np.flatnonzero(patch))]
    lines += [
        "*BOUNDARY",
        "HELD, 1, 3",
        "*MATERIAL, NAME=MATERIAL",
        "*ELASTIC",
        f"{_number(params.youngs_modulus_mpa)}, {_number(params.poisson_ratio)}",
        "*SOLID SECTION, ELSET=PART, MATERIAL=MATERIAL",
    ]
    return lines


def _solved_cases(
    params: CarriesLoadsParams, patches: Mapping[str, NDArray[np.bool_]]
) -> list[tuple[LoadCase, list[str]]]:
    """The load cases whose loads all have nodes, each with the set names of its loads."""
    named = [
        (case, [f"C{c}L{i}" for i in range(len(case.loads))])
        for c, case in enumerate(params.load_cases)
    ]
    return [(case, names) for case, names in named if all(name in patches for name in names)]


def _force_lines(
    case: LoadCase, names: list[str], patches: Mapping[str, NDArray[np.bool_]]
) -> list[str]:
    lines = ["*CLOAD, OP=NEW"]
    for name, load in zip(names, case.loads, strict=True):
        count = int(patches[name].sum())
        lines += [
            f"{name}, {axis + 1}, {_number(force / count)}"
            for axis, force in enumerate(load.force_n)
            if force != 0.0
        ]
    return lines


def input_deck(
    mesh: Mesh,
    params: CarriesLoadsParams,
    held: NDArray[np.bool_],
    patches: Mapping[str, NDArray[np.bool_]],
    *,
    stresses: bool = False,
) -> str:
    """The CalculiX input: one static step per load case whose loads all have nodes.

    ``patches`` maps the set name of each load, ``C<case>L<load>``, to its nodes. With
    ``stresses`` every step also prints the stress at each integration point.
    """
    lines = _model_lines(mesh, params, held, patches)
    # The direct solver's memory grows much faster than the mesh; a large mesh is solved
    # by conjugate gradients instead, which is slower and needs a fraction of the memory.
    large = len(mesh.nodes) > ITERATIVE_ABOVE_NODES
    static = "*STATIC, SOLVER=ITERATIVE CHOLESKY" if large else "*STATIC"
    for case, names in _solved_cases(params, patches):
        lines += ["*STEP", static, *_force_lines(case, names, patches)]
        for name in names:
            lines += [f"*NODE PRINT, NSET={name}", "U"]
        if stresses:
            lines += ["*EL PRINT, ELSET=PART", "S"]
        lines.append("*END STEP")
    return "\n".join(lines) + "\n"


def buckling_deck(
    mesh: Mesh,
    params: CarriesLoadsParams,
    held: NDArray[np.bool_],
    patches: Mapping[str, NDArray[np.bool_]],
) -> str:
    """The CalculiX input for one linear buckling step per load case whose loads all
    have nodes. A buckling step has no iterative solver, so a large mesh needs memory."""
    lines = _model_lines(mesh, params, held, patches)
    for case, names in _solved_cases(params, patches):
        lines += ["*STEP", "*BUCKLE", str(BUCKLING_MODES), *_force_lines(case, names, patches)]
        lines.append("*END STEP")
    return "\n".join(lines) + "\n"


def mean_displacements(dat: str) -> dict[str, NDArray[np.float64]]:
    """The mean displacement of each node set printed in a CalculiX ``.dat`` file."""
    rows: dict[str, list[list[float]]] = {}
    current: list[list[float]] | None = None
    for line in dat.splitlines():
        words = line.split()
        if line.lstrip().startswith("displacements"):
            current = rows.setdefault(words[words.index("set") + 1], [])
        elif len(words) == 4 and current is not None:
            current.append([float(v) for v in words[1:]])
    return {name: np.mean(values, axis=0) for name, values in rows.items() if values}


def stress_levels(dat: str, volumes: NDArray[np.float64]) -> list[float]:
    """For each step that printed stresses, the von Mises stress that all but
    ``STRESS_EXEMPT_FRACTION`` of the volume stays under. ``volumes`` are the elements'."""
    levels: list[float] = []
    for block in dat.split("stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz)")[1:]:
        rows = [
            line
            for line in block.splitlines()[1:]
            if len(line.split()) == 8 and line.split()[0].isdigit()
        ]
        table = np.array(" ".join(rows).split(), dtype=float).reshape(-1, 8)
        xx, yy, zz, xy, xz, yz = table[:, 2:].T
        von_mises = np.sqrt(
            ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) / 2 + 3 * (xy**2 + xz**2 + yz**2)
        )
        # Every integration point of an element stands for an equal share of its volume.
        element = table[:, 0].astype(np.int64) - 1
        share = volumes[element] / np.bincount(element, minlength=len(volumes))[element]
        order = np.argsort(von_mises)
        below = np.cumsum(share[order]) / share.sum()
        at = min(int(np.searchsorted(below, 1 - STRESS_EXEMPT_FRACTION)), len(order) - 1)
        levels.append(float(von_mises[order][at]))
    return levels


def buckling_factors(dat: str) -> list[float | None]:
    """For each buckling step, the smallest factor on its loads at which the part
    buckles (``None`` when it does not buckle under loads in this direction)."""
    factors: list[float | None] = []
    for block in dat.split("B U C K L I N G   F A C T O R   O U T P U T")[1:]:
        found = [
            float(w[1])
            for w in map(str.split, block.splitlines())
            if len(w) == 2 and w[0].isdigit()
        ]
        factors.append(min((f for f in found if f > 0), default=None))
    return factors


def solve(deck: str) -> str:
    """Run CalculiX on ``deck`` and return what it printed to its ``.dat`` file."""
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / f"{JOB}.inp").write_text(deck)
        done = subprocess.run(  # noqa: S603 - a fixed command on a file written here
            [SOLVER, JOB], cwd=tmp, capture_output=True, text=True, timeout=SOLVER_TIMEOUT_S
        )
        dat = Path(tmp) / f"{JOB}.dat"
        printed = dat.read_text() if dat.is_file() else ""
        # CalculiX can report an error, print no result and still exit with 0.
        if done.returncode != 0 or not printed.strip():
            output = (done.stdout + done.stderr).splitlines()
            # The first error says what went wrong; what follows it is mostly its echo.
            first = next((i for i, line in enumerate(output) if "*ERROR" in line), None)
            shown = output[-12:] if first is None else output[first : first + 12]
            raise RuntimeError(f"CalculiX failed (exit {done.returncode}): " + "\n".join(shown))
        return printed


@dataclass(frozen=True)
class Analysis:
    """What the loads do to a part, case by case. A case with a load that has no free
    material to act on has ``None`` everywhere."""

    moved: dict[str, list[NDArray[np.float64]] | None]  # mean displacement of each load's nodes
    stress: dict[str, float | None]  # empty unless asked for
    buckling: dict[str, float | None]  # empty unless asked for; None also when it never buckles
    problems: list[str]  # what was wrong with the setup
    nodes: int  # of the mesh: what the time to solve grows with


def analysis(
    step_path: Path,
    params: CarriesLoadsParams,
    *,
    stresses: bool = False,
    buckling: bool = False,
    max_nodes: int | None = None,
) -> Analysis:
    """Mesh the part and solve every load case. With ``max_nodes``, a mesh larger than
    that is not solved: a ``RuntimeError`` says how large it is."""
    mesh = mesh_step(step_path, params.mesh_size_mm)
    if max_nodes is not None and len(mesh.nodes) > max_nodes:
        raise RuntimeError(
            f"the mesh has {len(mesh.nodes)} nodes, more than {max_nodes}: above that the "
            "analysis changes to a solver that can take half an hour or more, and nothing "
            "else can be analysed meanwhile. Give a larger mesh_size_mm or simplify the "
            "shape, or set allow_slow to solve it as it is"
        )
    held = np.zeros(len(mesh.nodes), dtype=bool)
    for box in params.supports:
        held |= mesh.inside(box)
    problems: list[str] = []
    patches: dict[str, NDArray[np.bool_]] = {}
    if not held.any():
        problems.append("no material in a support")
    else:
        for c, case in enumerate(params.load_cases):
            for i, load in enumerate(case.loads):
                patch = mesh.inside(load.region) & ~held
                if patch.any():
                    patches[f"C{c}L{i}"] = patch
                else:
                    problems.append(f"{case.name}: no free material in a load region")
    solved = _solved_cases(params, patches)
    moved: dict[str, list[NDArray[np.float64]] | None] = {c.name: None for c in params.load_cases}
    stress: dict[str, float | None] = {}
    factor: dict[str, float | None] = {}
    if solved:
        printed = solve(input_deck(mesh, params, held, patches, stresses=stresses))
        means = mean_displacements(printed)
        moved |= {case.name: [means[name] for name in names] for case, names in solved}
        if stresses:
            corners = mesh.nodes[mesh.tets[:, :4]]
            edges = corners[:, 1:] - corners[:, :1]
            levels = stress_levels(printed, np.abs(np.linalg.det(edges)) / 6)
            stress = dict.fromkeys(moved) | {
                case.name: level for (case, _), level in zip(solved, levels, strict=True)
            }
        if buckling:
            factors = buckling_factors(solve(buckling_deck(mesh, params, held, patches)))
            factor = dict.fromkeys(moved) | {
                case.name: found for (case, _), found in zip(solved, factors, strict=True)
            }
    elif stresses or buckling:
        stress = dict.fromkeys(moved) if stresses else {}
        factor = dict.fromkeys(moved) if buckling else {}
    return Analysis(
        moved=moved, stress=stress, buckling=factor, problems=problems, nodes=len(mesh.nodes)
    )


def displacements(
    step_path: Path, params: CarriesLoadsParams
) -> tuple[dict[str, list[NDArray[np.float64]] | None], list[str]]:
    """The mean displacement of each load's nodes, case by case, and what was wrong with
    the setup."""
    found = analysis(step_path, params)
    return found.moved, found.problems


class CarriesLoads(Verifier):
    """Passes when no loaded region moves more than its case's ``max_deflection_mm``, and
    the mass, the stress and the buckling factor are within those limits that are given."""

    @property
    def name(self) -> str:
        return "carries_loads"

    def run(
        self,
        candidate_step_path: Path,
        hidden_dir: Path,
        params: Mapping[str, JsonValue],
    ) -> CheckResult:
        parsed = CarriesLoadsParams.model_validate(params)
        volume = self.load_candidate(candidate_step_path).volume
        mass = volume / MM3_PER_M3 * parsed.density_kg_per_m3
        found = analysis(
            candidate_step_path,
            parsed,
            stresses=parsed.max_stress_mpa is not None,
            buckling=parsed.min_buckling_factor is not None,
        )
        deflections: dict[str, float | None] = {
            name: None if vectors is None else max(float(np.linalg.norm(v)) for v in vectors)
            for name, vectors in found.moved.items()
        }
        solved = all(vectors is not None for vectors in found.moved.values())
        stiff = solved and all(
            deflections[case.name] <= case.max_deflection_mm  # type: ignore[operator]
            for case in parsed.load_cases
        )
        light = parsed.max_mass_kg is None or mass <= parsed.max_mass_kg
        measured: dict[str, JsonValue] = {"mass_kg": mass, "deflection_mm": deflections}  # type: ignore[dict-item]
        expected: dict[str, JsonValue] = {
            "max_mass_kg": parsed.max_mass_kg,
            "max_deflection_mm": {c.name: c.max_deflection_mm for c in parsed.load_cases},
        }
        strong = stable = solved
        if parsed.max_stress_mpa is not None:
            measured["stress_mpa"] = found.stress  # type: ignore[assignment]
            expected["max_stress_mpa"] = parsed.max_stress_mpa
            strong = solved and all(v <= parsed.max_stress_mpa for v in found.stress.values())  # type: ignore[operator]
        if parsed.min_buckling_factor is not None:
            measured["buckling_factor"] = found.buckling  # type: ignore[assignment]
            expected["min_buckling_factor"] = parsed.min_buckling_factor
            # No factor on a solved case means it does not buckle under these loads.
            stable = solved and all(
                v is None or v >= parsed.min_buckling_factor for v in found.buckling.values()
            )
        return CheckResult(
            name=self.name,
            passed=stiff and light and strong and stable,
            measured=measured,
            expected=expected,
            details="; ".join(found.problems),
        )
