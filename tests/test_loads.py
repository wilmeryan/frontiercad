"""CarriesLoads against beam theory. The analyses need CalculiX (``ccx``), which the
grader image has; without it on the path they are skipped."""

from __future__ import annotations

import ctypes
import math
import shutil
from pathlib import Path
from typing import Any

import cadquery as cq
import numpy as np
import pytest
from pydantic import ValidationError

from frontiercad.canary import CANARY_STRING
from frontiercad.results.grading import DockerGradingBackend
from frontiercad.tasks.models import CheckSpec, GraderConfig
from frontiercad.verifiers import CandidateError, loads
from frontiercad.verifiers.loads import (
    Box,
    CarriesLoads,
    CarriesLoadsParams,
    input_deck,
    mean_displacements,
    mesh_step,
)
from tests.conftest import ShapeWriter

needs_solver = pytest.mark.skipif(shutil.which("ccx") is None, reason="CalculiX is not installed")

MODULUS, FORCE, LENGTH, WIDTH = 70000.0, 10.0, 100.0, 10.0


def tip_load(force: tuple[float, float, float], limit: float, height: float) -> dict[str, Any]:
    region = {"min": [LENGTH, 0, 0], "max": [LENGTH, WIDTH, height]}
    return {
        "name": "tip",
        "loads": [{"region": region, "force_n": list(force)}],
        "max_deflection_mm": limit,
    }


def cantilever(height: float, mesh_size: float, **changes: Any) -> dict[str, Any]:
    """A beam along x, fixed on its face at x = 0, with the tip pushed down."""
    return {
        "youngs_modulus_mpa": MODULUS,
        "poisson_ratio": 0.3,
        "density_kg_per_m3": 2700.0,
        "mesh_size_mm": mesh_size,
        "supports": [{"min": [0, 0, 0], "max": [0, WIDTH, height]}],
        "load_cases": [tip_load((0, 0, -FORCE), 1000.0, height)],
        **changes,
    }


def theory(height: float, width: float = WIDTH) -> float:
    """Tip deflection of the cantilever, bending plus shear."""
    inertia = width * height**3 / 12
    shear_modulus = MODULUS / 2.6
    return FORCE * LENGTH**3 / (3 * MODULUS * inertia) + 1.2 * FORCE * LENGTH / (
        shear_modulus * width * height
    )


def beam(write_step: ShapeWriter, height: float) -> Path:
    shape = cq.Workplane("XY").box(LENGTH, WIDTH, height, centered=False)
    return write_step(shape, f"beam-{height}.step")


def deflection(result: Any, case: str = "tip") -> float:
    return result.measured["deflection_mm"][case]


@needs_solver
class TestCarriesLoads:
    @pytest.mark.parametrize(("height", "mesh_size"), [(10.0, 4.0), (4.0, 4.0), (1.6, 2.0)])
    def test_matches_beam_theory_down_to_a_wall_thinner_than_the_mesh(
        self, write_step: ShapeWriter, tmp_path: Path, height: float, mesh_size: float
    ) -> None:
        result = CarriesLoads().run(
            beam(write_step, height), tmp_path, cantilever(height, mesh_size)
        )
        assert deflection(result) == pytest.approx(theory(height), rel=0.03)

    def test_the_limit_decides(self, write_step: ShapeWriter, tmp_path: Path) -> None:
        step = beam(write_step, 4.0)
        expected = theory(4.0)
        for limit, passed in ((expected * 1.1, True), (expected * 0.9, False)):
            params = cantilever(4.0, 4.0, load_cases=[tip_load((0, 0, -FORCE), limit, 4.0)])
            result = CarriesLoads().run(step, tmp_path, params)
            assert result.passed is passed
            assert result.expected == {"max_mass_kg": None, "max_deflection_mm": {"tip": limit}}

    def test_buckling_matches_euler_and_the_limit_decides(
        self, write_step: ShapeWriter, tmp_path: Path
    ) -> None:
        # A column fixed at one end and free at the other, pushed along its length.
        step = beam(write_step, 4.0)
        euler = math.pi**2 * MODULUS * (WIDTH * 4.0**3 / 12) / (4 * LENGTH**2) / FORCE
        pushed = [tip_load((-FORCE, 0, 0), 1000.0, 4.0)]
        for limit, passed in ((euler * 0.9, True), (euler * 1.1, False)):
            params = cantilever(4.0, 4.0, load_cases=pushed, min_buckling_factor=limit)
            result = CarriesLoads().run(step, tmp_path, params)
            assert result.passed is passed
            assert result.measured["buckling_factor"]["tip"] == pytest.approx(euler, rel=0.03)  # type: ignore[index,call-overload]

    def test_a_part_in_tension_does_not_buckle(
        self, write_step: ShapeWriter, tmp_path: Path
    ) -> None:
        pulled = [tip_load((FORCE, 0, 0), 1000.0, 4.0)]
        params = cantilever(4.0, 4.0, load_cases=pulled, min_buckling_factor=1e6)
        result = CarriesLoads().run(beam(write_step, 4.0), tmp_path, params)
        assert result.passed
        assert result.measured["buckling_factor"] == {"tip": None}  # type: ignore[index,call-overload]

    def test_stress_matches_bending_theory_and_the_limit_decides(
        self, write_step: ShapeWriter, tmp_path: Path
    ) -> None:
        # Bending stress falls off linearly along the beam and towards its middle plane,
        # so a share s of the volume lies above s' of the stress at the root where
        # 1 - s' + s' ln s' = s: for 1% that is 0.863 of the root stress.
        step = beam(write_step, 10.0)
        expected = 0.863 * 6 * FORCE * LENGTH / (WIDTH * 10.0**2)
        for limit, passed in ((expected * 1.15, True), (expected * 0.85, False)):
            result = CarriesLoads().run(step, tmp_path, cantilever(10.0, 4.0, max_stress_mpa=limit))
            assert result.passed is passed
            assert result.measured["stress_mpa"]["tip"] == pytest.approx(expected, rel=0.06)  # type: ignore[index,call-overload]

    def test_each_case_gets_its_own_stress_and_buckling_factor(
        self, write_step: ShapeWriter, tmp_path: Path
    ) -> None:
        cases = [
            {**tip_load((0, 0, -FORCE), 1000.0, 4.0), "name": "bent"},
            {**tip_load((-FORCE, 0, 0), 1000.0, 4.0), "name": "pushed"},
        ]
        params = cantilever(
            4.0, 4.0, load_cases=cases, max_stress_mpa=1e6, min_buckling_factor=1e-6
        )
        measured: Any = CarriesLoads().run(beam(write_step, 4.0), tmp_path, params).measured
        assert measured["stress_mpa"]["bent"] > 50 * measured["stress_mpa"]["pushed"]
        assert measured["buckling_factor"]["pushed"] < measured["buckling_factor"]["bent"] / 2

    def test_stress_and_buckling_are_left_out_unless_limited(
        self, write_step: ShapeWriter, tmp_path: Path
    ) -> None:
        result = CarriesLoads().run(beam(write_step, 4.0), tmp_path, cantilever(4.0, 4.0))
        assert set(result.measured) == {"mass_kg", "deflection_mm"}  # type: ignore[arg-type]

    def test_too_heavy_fails_though_stiff_enough(
        self, write_step: ShapeWriter, tmp_path: Path
    ) -> None:
        step = beam(write_step, 4.0)
        mass = LENGTH * WIDTH * 4.0 / 1e9 * 2700.0
        light = CarriesLoads().run(step, tmp_path, cantilever(4.0, 4.0, max_mass_kg=mass * 1.01))
        heavy = CarriesLoads().run(step, tmp_path, cantilever(4.0, 4.0, max_mass_kg=mass * 0.99))
        assert light.passed and not heavy.passed
        assert heavy.measured["mass_kg"] == pytest.approx(mass)  # type: ignore[index,call-overload]

    def test_each_case_carries_only_its_own_loads(
        self, write_step: ShapeWriter, tmp_path: Path
    ) -> None:
        step = beam(write_step, 4.0)
        sideways = {**tip_load((0, FORCE, 0), 1000.0, 4.0), "name": "side"}
        both = cantilever(4.0, 4.0)
        both["load_cases"] = [both["load_cases"][0], sideways]
        result = CarriesLoads().run(step, tmp_path, both)
        assert deflection(result) == pytest.approx(theory(4.0), rel=0.03)
        # Sideways the beam is 10 deep and 4 wide.
        assert deflection(result, "side") == pytest.approx(theory(WIDTH, 4.0), rel=0.03)

    def test_loads_of_one_case_act_together(self, write_step: ShapeWriter, tmp_path: Path) -> None:
        step = beam(write_step, 4.0)
        region = {"min": [LENGTH, 0, 0], "max": [LENGTH, WIDTH, 4.0]}
        pair = {
            "name": "tip",
            "loads": [
                {"region": region, "force_n": [0, 0, -FORCE]},
                {"region": region, "force_n": [0, 0, FORCE / 2]},
            ],
            "max_deflection_mm": 1000.0,
        }
        result = CarriesLoads().run(step, tmp_path, cantilever(4.0, 4.0, load_cases=[pair]))
        assert deflection(result) == pytest.approx(theory(4.0) / 2, rel=0.03)

    def test_a_case_with_no_material_under_its_load_fails_and_the_others_are_still_measured(
        self, write_step: ShapeWriter, tmp_path: Path
    ) -> None:
        step = beam(write_step, 4.0)
        beyond = {"min": [LENGTH + 5, 0, 0], "max": [LENGTH + 6, WIDTH, 4.0]}
        missing = {
            "name": "beyond",
            "loads": [{"region": beyond, "force_n": [0, 0, -1]}],
            "max_deflection_mm": 1000.0,
        }
        params = cantilever(4.0, 4.0)
        params["load_cases"] = [missing, params["load_cases"][0]]
        result = CarriesLoads().run(step, tmp_path, params)
        assert not result.passed
        assert result.details == "beyond: no free material in a load region"
        assert deflection(result, "beyond") is None
        assert deflection(result) == pytest.approx(theory(4.0), rel=0.03)


class TestWithoutTheSolver:
    def test_a_part_that_reaches_no_support_fails(
        self, write_step: ShapeWriter, tmp_path: Path
    ) -> None:
        params = cantilever(4.0, 4.0, supports=[{"min": [-9, 0, 0], "max": [-8, 1, 1]}])
        result = CarriesLoads().run(beam(write_step, 4.0), tmp_path, params)
        assert not result.passed
        assert result.details == "no material in a support"
        assert result.measured == {"mass_kg": pytest.approx(0.0108), "deflection_mm": {"tip": None}}

    def test_unreadable_candidate_is_a_candidate_error(self, tmp_path: Path) -> None:
        garbage = tmp_path / "garbage.step"
        garbage.write_text("not a step file")
        with pytest.raises(CandidateError):
            CarriesLoads().run(garbage, tmp_path, cantilever(4.0, 4.0))

    def test_a_part_the_mesher_refuses_is_a_candidate_error(self, tmp_path: Path) -> None:
        garbage = tmp_path / "garbage.step"
        garbage.write_text("not a step file")
        with pytest.raises(CandidateError, match="could not be meshed"):
            mesh_step(garbage, 4.0)

    def test_a_mesher_crash_fails_the_part_and_not_the_grader(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Reading address 1 kills the meshing process the way a gmsh crash does.
        monkeypatch.setattr(loads, "_mesh", ctypes.string_at)
        with pytest.raises(CandidateError, match="mesher crashed"):
            mesh_step(1, 8)  # type: ignore[arg-type]

    @needs_solver
    def test_a_solver_error_without_a_result_is_an_error(self) -> None:
        # The element is inside out. CalculiX says so, prints nothing and exits with 0.
        deck = (
            "*NODE\n1, 0, 0, 0\n2, 1, 0, 0\n3, 0, 1, 0\n4, 0, 0, 1\n"
            "*ELEMENT, TYPE=C3D4, ELSET=ALL\n1, 1, 3, 2, 4\n"
            "*NSET, NSET=C0L0\n4\n"
            "*MATERIAL, NAME=M\n*ELASTIC\n70000, 0.3\n"
            "*SOLID SECTION, ELSET=ALL, MATERIAL=M\n"
            "*STEP\n*STATIC\n*BOUNDARY\n1, 1, 3\n2, 1, 3\n3, 1, 3\n"
            "*CLOAD\n4, 3, -1\n*NODE PRINT, NSET=C0L0\nU\n*END STEP\n"
        )
        with pytest.raises(RuntimeError, match="nonpositive jacobian"):
            loads.solve(deck)

    def test_bad_params_are_rejected(self, write_step: ShapeWriter, tmp_path: Path) -> None:
        step = beam(write_step, 4.0)
        for changes in ({"cell_mm": 1.0}, {"supports": []}, {"poisson_ratio": 0.5}):
            with pytest.raises(ValidationError):
                CarriesLoads().run(step, tmp_path, cantilever(4.0, 4.0, **changes))

    def test_mesh_fills_the_part_with_ten_node_tetrahedra(self, write_step: ShapeWriter) -> None:
        mesh = mesh_step(beam(write_step, 4.0), 4.0)
        corners = mesh.nodes[mesh.tets[:, :4]]
        volumes = np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6
        assert mesh.tets.shape[1] == 10
        assert abs(volumes).sum() == pytest.approx(LENGTH * WIDTH * 4.0)
        assert set(np.unique(mesh.tets)) == set(range(len(mesh.nodes)))
        end = mesh.inside(Box(min=(LENGTH, 0, 0), max=(LENGTH, WIDTH, 4.0)))
        assert end.any() and np.all(mesh.nodes[end, 0] == pytest.approx(LENGTH))

    def test_input_deck_shares_each_force_and_skips_a_case_without_nodes(
        self, write_step: ShapeWriter
    ) -> None:
        params = cantilever(4.0, 4.0)
        params["load_cases"] = [params["load_cases"][0], {**params["load_cases"][0], "name": "b"}]
        parsed = CarriesLoadsParams.model_validate(params)
        mesh = mesh_step(beam(write_step, 4.0), 4.0)
        held = mesh.inside(parsed.supports[0])
        patch = mesh.inside(parsed.load_cases[0].loads[0].region)
        deck = input_deck(mesh, parsed, held, {"C0L0": patch})
        assert deck.count("*STEP") == 1
        assert f"C0L0, 3, {-FORCE / int(patch.sum()):.12e}" in deck
        assert "C0L0, 1," not in deck and "C1L0" not in deck
        assert "HELD, 1, 3" in deck

    def test_a_large_mesh_is_solved_iteratively(
        self, write_step: ShapeWriter, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        parsed = CarriesLoadsParams.model_validate(cantilever(4.0, 4.0))
        mesh = mesh_step(beam(write_step, 4.0), 4.0)
        held = mesh.inside(parsed.supports[0])
        patch = mesh.inside(parsed.load_cases[0].loads[0].region)
        assert "*STATIC\n" in input_deck(mesh, parsed, held, {"C0L0": patch})
        monkeypatch.setattr(loads, "ITERATIVE_ABOVE_NODES", len(mesh.nodes) - 1)
        assert "*STATIC, SOLVER=ITERATIVE CHOLESKY\n" in input_deck(
            mesh, parsed, held, {"C0L0": patch}
        )

    def test_no_number_in_the_input_deck_is_longer_than_calculix_reads(
        self, write_step: ShapeWriter
    ) -> None:
        # CalculiX reads 20 characters of a field. A node a rounding error off a plane,
        # written in full, is longer than that and stops the solver.
        parsed = CarriesLoadsParams.model_validate(cantilever(4.0, 4.0))
        mesh = mesh_step(beam(write_step, 4.0), 4.0)
        mesh.nodes[0] = (77.25, -2.4507211969085167e-15, 1e-300)
        held = mesh.inside(parsed.supports[0])
        patch = mesh.inside(parsed.load_cases[0].loads[0].region)
        deck = input_deck(mesh, parsed, held, {"C0L0": patch})
        fields = [field.strip() for line in deck.splitlines() for field in line.split(",")]
        assert max(len(field) for field in fields) <= 20
        assert "-2.450721196909e-15" in deck

    def test_reads_the_mean_displacement_of_each_set(self) -> None:
        dat = (
            "\n displacements (vx,vy,vz) for set C0L0 and time  0.1000000E+01\n\n"
            "         5  1.000000E-03  0.000000E+00 -2.000000E-01\n"
            "         9  3.000000E-03  0.000000E+00 -4.000000E-01\n"
            "\n displacements (vx,vy,vz) for set C1L0 and time  0.2000000E+01\n\n"
            "         7  0.000000E+00  5.000000E-01  0.000000E+00\n"
        )
        moved = mean_displacements(dat)
        assert moved["C0L0"] == pytest.approx([2e-3, 0.0, -0.3])
        assert moved["C1L0"] == pytest.approx([0.0, 0.5, 0.0])


@pytest.mark.docker
def test_the_grader_image_runs_the_analysis(write_step: ShapeWriter, tmp_path: Path) -> None:
    step = beam(write_step, 4.0)
    hidden = tmp_path / "hidden"
    hidden.mkdir()
    for factor, score in ((1.1, 1.0), (0.9, 0.0)):
        case = tip_load((0, 0, -FORCE), theory(4.0) * factor, 4.0)
        check = CheckSpec(
            name="carries",
            verifier="carries_loads",
            hard_gate=True,
            params=cantilever(4.0, 4.0, load_cases=[case]),
        )
        report = DockerGradingBackend().grade(
            GraderConfig(canary=CANARY_STRING, checks=(check,)), step, hidden
        )
        assert report.verifier_errors == ()
        assert report.score == score
