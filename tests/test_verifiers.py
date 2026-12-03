from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import cadquery as cq
import pytest
from pydantic import JsonValue, ValidationError

from frontiercad.canary import CANARY_STRING
from frontiercad.tasks.models import CheckSpec, GraderConfig
from frontiercad.verifiers import (
    CandidateError,
    CheckResult,
    GradeReport,
    Verifier,
    VerifierRegistry,
    scorer_digest,
    scorer_source_files,
)
from frontiercad.verifiers.assembly import SolidsDoNotOverlap
from frontiercad.verifiers.bounding_box import BoundingBoxWithin
from frontiercad.verifiers.face_types import FaceTypeCounts
from frontiercad.verifiers.grader import SKIPPED, Grader
from frontiercad.verifiers.holes import HoleAxesAligned
from frontiercad.verifiers.interference import NoInterference
from frontiercad.verifiers.mass import MassBelow
from frontiercad.verifiers.material import MaterialPresent
from frontiercad.verifiers.pipes import PipeRoutes
from frontiercad.verifiers.registry import default_registry
from frontiercad.verifiers.sweep import MechanismSweep, RotationSweep
from frontiercad.verifiers.valid_solid import ValidSolid
from frontiercad.verifiers.volume import VolumeWithin
from tests.conftest import ShapeWriter


@pytest.fixture
def plate(write_step: ShapeWriter) -> Path:
    """A 40 x 20 x 10 block centred on the origin with a 4 mm through hole along Z at x = 10."""
    shape = cq.Workplane("XY").box(40, 20, 10).faces(">Z").workplane().pushPoints([(10, 0)]).hole(4)
    return write_step(shape, "plate.step")


@pytest.fixture
def garbage(tmp_path: Path) -> Path:
    path = tmp_path / "garbage.step"
    path.write_text("not a step file")
    return path


class TestValidSolid:
    def test_passes_for_one_valid_solid(self, plate: Path, tmp_path: Path) -> None:
        result = ValidSolid().run(plate, tmp_path, {})
        assert result.passed
        assert isinstance(result.measured, dict)
        assert result.measured["solids"] == 1

    def test_unreadable_file_fails_the_check(self, garbage: Path, tmp_path: Path) -> None:
        result = ValidSolid().run(garbage, tmp_path, {})
        assert not result.passed
        assert "could not read" in result.details

    def test_missing_file_fails_the_check(self, tmp_path: Path) -> None:
        assert not ValidSolid().run(tmp_path / "none.step", tmp_path, {}).passed

    def test_wrong_solid_count_fails(self, write_step: ShapeWriter, tmp_path: Path) -> None:
        two = cq.Workplane("XY").pushPoints([(0, 0), (50, 0)]).box(10, 10, 10)
        path = write_step(two, "two.step")
        assert not ValidSolid().run(path, tmp_path, {}).passed
        assert ValidSolid().run(path, tmp_path, {"solid_count": 2}).passed

    def test_a_sealed_cavity_can_be_forbidden(
        self, write_step: ShapeWriter, tmp_path: Path
    ) -> None:
        hollow = write_step(
            cq.Workplane("XY").box(20, 20, 20).cut(cq.Workplane("XY").sphere(6)), "h.step"
        )
        drilled = write_step(
            cq.Workplane("XY").box(20, 20, 20).faces(">Z").workplane().hole(6), "d.step"
        )
        strict = {"allow_enclosed_voids": False}
        result = ValidSolid().run(hollow, tmp_path, strict)
        assert not result.passed
        assert result.measured["enclosed_voids"] == 1  # type: ignore[index,call-overload]
        assert ValidSolid().run(hollow, tmp_path, {}).passed
        assert ValidSolid().run(drilled, tmp_path, strict).passed


class TestBoundingBoxWithin:
    def test_inside_and_outside(self, plate: Path, tmp_path: Path) -> None:
        inside: dict[str, JsonValue] = {"min": [-20, -10, -5], "max": [20, 10, 5]}
        assert BoundingBoxWithin().run(plate, tmp_path, inside).passed
        too_small: dict[str, JsonValue] = {"min": [-20, -10, -5], "max": [20, 10, 4.9]}
        result = BoundingBoxWithin().run(plate, tmp_path, too_small)
        assert not result.passed
        assert isinstance(result.measured, dict)
        assert result.measured["max"] == pytest.approx([20, 10, 5])

    def test_tolerance(self, plate: Path, tmp_path: Path) -> None:
        params: dict[str, JsonValue] = {"min": [-20, -10, -5], "max": [20, 10, 4.99]}
        assert not BoundingBoxWithin().run(plate, tmp_path, params).passed
        assert BoundingBoxWithin().run(plate, tmp_path, params | {"tolerance": 0.02}).passed


class TestVolumeWithin:
    def test_bounds(self, plate: Path, tmp_path: Path) -> None:
        volume = VolumeWithin().run(plate, tmp_path, {"min_mm3": 1}).measured
        assert isinstance(volume, float)
        assert 7800 < volume < 8000
        assert VolumeWithin().run(plate, tmp_path, {"min_mm3": 7000, "max_mm3": 8000}).passed
        assert not VolumeWithin().run(plate, tmp_path, {"min_mm3": 8000}).passed
        assert not VolumeWithin().run(plate, tmp_path, {"max_mm3": 7000}).passed

    def test_needs_a_bound(self, plate: Path, tmp_path: Path) -> None:
        with pytest.raises(ValidationError):
            VolumeWithin().run(plate, tmp_path, {})


class TestMassBelow:
    def test_mass_is_volume_times_density(self, plate: Path, tmp_path: Path) -> None:
        heavy = MassBelow().run(plate, tmp_path, {"density_kg_per_m3": 7850, "max_mass_kg": 0.05})
        assert not heavy.passed
        assert isinstance(heavy.measured, float)
        assert heavy.measured == pytest.approx(7874.3 * 7850 / 1e9, rel=1e-3)
        light = MassBelow().run(plate, tmp_path, {"density_kg_per_m3": 2700, "max_mass_kg": 0.05})
        assert light.passed


class TestNoInterference:
    def test_overlap_touching_and_clear(
        self, plate: Path, write_step: ShapeWriter, tmp_path: Path
    ) -> None:
        hidden = tmp_path
        write_step(cq.Workplane("XY").box(10, 10, 10), "overlap.step")
        write_step(cq.Workplane("XY").box(10, 10, 10).translate((0, 0, 10)), "touching.step")
        write_step(cq.Workplane("XY").circle(1.9).extrude(40).translate((10, 0, -20)), "pin.step")
        overlapping = NoInterference().run(plate, hidden, {"others": ["overlap.step"]})
        assert not overlapping.passed
        assert overlapping.measured == {"overlap.step": pytest.approx(1000.0)}
        assert NoInterference().run(plate, hidden, {"others": ["touching.step"]}).passed
        # A pin through the hole clears the part.
        assert NoInterference().run(plate, hidden, {"others": ["pin.step", "touching.step"]}).passed

    def test_missing_hidden_file_is_not_a_candidate_error(
        self, plate: Path, tmp_path: Path
    ) -> None:
        with pytest.raises(Exception) as caught:
            NoInterference().run(plate, tmp_path, {"others": ["absent.step"]})
        assert not isinstance(caught.value, CandidateError)


class TestHoleAxesAligned:
    AXIS: Mapping[str, JsonValue] = {"point": [10, 0, 0], "direction": [0, 0, 1]}

    def test_coaxial_hole_matches(self, plate: Path, tmp_path: Path) -> None:
        result = HoleAxesAligned().run(plate, tmp_path, {"axes": [dict(self.AXIS)]})
        assert result.passed
        assert result.details == "1 of 1 axes matched"

    def test_reversed_direction_still_matches(self, plate: Path, tmp_path: Path) -> None:
        axis: dict[str, JsonValue] = {"point": [10, 0, 99], "direction": [0, 0, -2]}
        assert HoleAxesAligned().run(plate, tmp_path, {"axes": [axis]}).passed

    def test_offset_hole_fails(self, plate: Path, tmp_path: Path) -> None:
        axis: dict[str, JsonValue] = {"point": [10.2, 0, 0], "direction": [0, 0, 1]}
        result = HoleAxesAligned().run(plate, tmp_path, {"axes": [axis]})
        assert not result.passed
        assert (
            HoleAxesAligned()
            .run(plate, tmp_path, {"axes": [axis], "position_tolerance_mm": 0.25})
            .passed
        )

    def test_tilted_axis_fails(self, plate: Path, tmp_path: Path) -> None:
        axis: dict[str, JsonValue] = {"point": [10, 0, 0], "direction": [0.05, 0, 1]}
        assert not HoleAxesAligned().run(plate, tmp_path, {"axes": [axis]}).passed

    def test_diameter_range(self, plate: Path, tmp_path: Path) -> None:
        ok: dict[str, JsonValue] = {
            "axes": [dict(self.AXIS)],
            "min_diameter_mm": 3.9,
            "max_diameter_mm": 4.1,
        }
        assert HoleAxesAligned().run(plate, tmp_path, ok).passed
        too_big: dict[str, JsonValue] = {"axes": [dict(self.AXIS)], "min_diameter_mm": 5}
        assert not HoleAxesAligned().run(plate, tmp_path, too_big).passed

    def test_a_boss_is_not_a_hole(self, write_step: ShapeWriter, tmp_path: Path) -> None:
        boss = write_step(cq.Workplane("XY").circle(2).extrude(10), "boss.step")
        axis: dict[str, JsonValue] = {"point": [0, 0, 0], "direction": [0, 0, 1]}
        result = HoleAxesAligned().run(boss, tmp_path, {"axes": [axis]})
        assert not result.passed
        assert result.measured == [None]

    def test_every_axis_needs_a_hole(self, plate: Path, tmp_path: Path) -> None:
        other: dict[str, JsonValue] = {"point": [-10, 0, 0], "direction": [0, 0, 1]}
        result = HoleAxesAligned().run(plate, tmp_path, {"axes": [dict(self.AXIS), other]})
        assert not result.passed
        assert result.details == "1 of 2 axes matched"


class TestFaceTypeCounts:
    def test_bounds(self, plate: Path, tmp_path: Path) -> None:
        result = FaceTypeCounts().run(plate, tmp_path, {"min": {"cylinder": 1, "plane": 6}})
        assert result.passed
        assert isinstance(result.measured, dict)
        assert result.measured["cylinder"] == 1
        assert not FaceTypeCounts().run(plate, tmp_path, {"min": {"cylinder": 2}}).passed
        assert not FaceTypeCounts().run(plate, tmp_path, {"max": {"plane": 5}}).passed
        assert FaceTypeCounts().run(plate, tmp_path, {"max": {"bspline": 0}}).passed

    def test_unknown_surface_type_is_a_config_error(self, plate: Path, tmp_path: Path) -> None:
        with pytest.raises(ValidationError):
            FaceTypeCounts().run(plate, tmp_path, {"min": {"hyperboloid": 1}})


class TestMaterialPresent:
    def test_filled_partly_filled_and_empty(self, write_step: ShapeWriter, tmp_path: Path) -> None:
        box = cq.Workplane("XY").box(20, 20, 10)
        part = write_step(box.faces(">Z").workplane().hole(4.0), "part.step")
        write_step(cq.Workplane("XY").box(5, 5, 10).translate((6, 6, 0)), "wall.step")
        write_step(cq.Workplane("XY").circle(4.0).extrude(10).translate((0, 0, -5)), "plug.step")
        write_step(cq.Workplane("XY").box(5, 5, 5).translate((30, 0, 0)), "outside.step")
        assert MaterialPresent().run(part, tmp_path, {"others": ["wall.step"]}).passed
        # The 4 mm hole removes a quarter of the 8 mm plug.
        plug = MaterialPresent().run(part, tmp_path, {"others": ["plug.step"]})
        assert not plug.passed
        assert plug.measured == {"plug.step": pytest.approx(0.75, abs=1e-3)}
        assert (
            MaterialPresent()
            .run(part, tmp_path, {"others": ["plug.step"], "min_fraction": 0.7})
            .passed
        )
        outside = MaterialPresent().run(part, tmp_path, {"others": ["wall.step", "outside.step"]})
        assert not outside.passed
        assert outside.measured == {"wall.step": pytest.approx(1.0), "outside.step": 0.0}

    def test_missing_hidden_file_is_not_a_candidate_error(self, tmp_path: Path) -> None:
        part = tmp_path / "part.step"
        cq.exporters.export(cq.Workplane("XY").box(1, 1, 1), str(part))
        with pytest.raises(Exception) as caught:
            MaterialPresent().run(part, tmp_path, {"others": ["absent.step"]})
        assert not isinstance(caught.value, CandidateError)


class TestRotationSweep:
    """Two meshing "gears" with one tooth each are enough: a paddle on a hub that
    turns inside a slotted ring turning with it."""

    AXIS: Mapping[str, JsonValue] = {"point": [0, 0, 0], "direction": [0, 0, 1]}

    def params(self, **extra: JsonValue) -> dict[str, JsonValue]:
        return {
            "other": "paddle.step",
            "other_axis": self.AXIS,
            "candidate_axis": self.AXIS,
            "ratio": 1.0,
            "end_deg": 90.0,
            "steps": 6,
            **extra,
        }

    @pytest.fixture
    def ring(self, write_step: ShapeWriter) -> Path:
        """A ring with a 6 mm wide slot along +x, and the 5 mm paddle that sits in it."""
        slot = cq.Workplane("XY").box(40, 6, 10).translate((20, 0, 0))
        write_step(cq.Workplane("XY").box(20, 5, 10).translate((20, 0, 0)), "paddle.step")
        return write_step(
            cq.Workplane("XY").circle(30).circle(10).extrude(5).cut(slot), "ring.step"
        )

    def test_turning_together_clears_and_standing_still_jams(
        self, ring: Path, tmp_path: Path
    ) -> None:
        together = RotationSweep().run(ring, tmp_path, self.params())
        assert together.passed
        assert together.measured["positions"] == 7  # type: ignore[index]
        still = RotationSweep().run(ring, tmp_path, self.params(ratio=0.0))
        assert not still.passed
        assert still.measured["max_common_volume_mm3"] > 100.0  # type: ignore[index,operator]

    def test_play_limit(self, ring: Path, tmp_path: Path) -> None:
        # The paddle is 0.5 mm clear on each side; its outer end at radius 30 touches the
        # slot after about 1 degree.
        assert RotationSweep().run(ring, tmp_path, self.params(play_deg=4.0)).passed
        loose = RotationSweep().run(ring, tmp_path, self.params(play_deg=0.5))
        assert not loose.passed
        assert loose.measured["loose_positions"] == 7  # type: ignore[index]

    def test_candidate_on_its_own_axis(self, write_step: ShapeWriter, tmp_path: Path) -> None:
        """A counter-rotating pair: the candidate turns about x = 50 the other way."""
        write_step(cq.Workplane("XY").box(20, 5, 10).translate((20, 0, 0)), "paddle.step")
        far = write_step(cq.Workplane("XY").box(10, 5, 10).translate((45, 0, 0)), "far.step")
        params = self.params(
            ratio=-1.0, candidate_axis={"point": [50, 0, 0], "direction": [0, 0, 1]}, end_deg=40.0
        )
        assert RotationSweep().run(far, tmp_path, params).passed
        params["ratio"] = 1.0
        params["end_deg"] = 180.0
        assert RotationSweep().run(far, tmp_path, params).passed


class TestAssemblyChecks:
    AXIS: Mapping[str, JsonValue] = {"point": [0, 0, 0], "direction": [0, 0, 1]}
    FAR_AXIS: Mapping[str, JsonValue] = {"point": [50, 0, 0], "direction": [0, 0, 1]}

    @staticmethod
    def assembly(write_step: ShapeWriter, *parts: cq.Workplane) -> Path:
        compound = cq.Compound.makeCompound([part.val() for part in parts])  # type: ignore[list-item]
        return write_step(cq.Workplane("XY").add(compound), "assembly.step")

    def test_overlapping_pairs_are_named(self, write_step: ShapeWriter, tmp_path: Path) -> None:
        box = cq.Workplane("XY").box(10, 10, 10)
        far = box.translate((40, 0, 0))
        touching = self.assembly(write_step, box, box.translate((10, 0, 0)), far)
        assert SolidsDoNotOverlap().run(touching, tmp_path, {}).passed
        clash = self.assembly(write_step, box, box.translate((9, 0, 0)), far)
        result = SolidsDoNotOverlap().run(clash, tmp_path, {})
        assert not result.passed
        assert result.measured == {
            "solids": 3,
            "overlapping_pairs": [{"solids": [0, 1], "common_volume_mm3": pytest.approx(100.0)}],
        }

    def test_mechanism_sweep_turns_the_solids_on_each_axis(
        self, write_step: ShapeWriter, tmp_path: Path
    ) -> None:
        """Two parallel bars, one on each axis 50 mm apart, over a base plate on neither.
        Turned the same way they stay parallel; short bars never meet, long ones meet
        end to end once they point along the line between the axes."""
        plate = cq.Workplane("XY").box(200, 60, 2).translate((25, 0, -20))
        params: dict[str, JsonValue] = {
            "driver_axis": self.AXIS,
            "driven_axis": self.FAR_AXIS,
            "ratio": 1.0,
            "end_deg": 180.0,
            "steps": 12,
        }

        def bars(length: float) -> Path:
            bar = cq.Workplane("XY").box(6, length, 6)
            return self.assembly(write_step, plate, bar, bar.translate((50, 0, 0)))

        assert MechanismSweep().run(bars(40), tmp_path, params).passed
        jam = MechanismSweep().run(bars(80), tmp_path, params)
        assert not jam.passed
        assert jam.measured["at_deg"] == 90.0  # type: ignore[index]

    def test_mechanism_sweep_needs_a_solid_on_each_axis(
        self, write_step: ShapeWriter, tmp_path: Path
    ) -> None:
        path = self.assembly(write_step, cq.Workplane("XY").box(60, 6, 6))
        params: dict[str, JsonValue] = {
            "driver_axis": self.AXIS,
            "driven_axis": self.FAR_AXIS,
            "ratio": 1.0,
            "end_deg": 90.0,
            "steps": 2,
        }
        missing = MechanismSweep().run(path, tmp_path, params)
        assert not missing.passed
        assert missing.measured == {"solids_on_axis": 0, "axis_point": [50.0, 0.0, 0.0]}


def bar(points: Sequence[tuple[float, float, float]], radius: float, bend: float) -> cq.Workplane:
    """A round bar along the polyline ``points``, its corners rounded to radius ``bend``."""
    pts = [cq.Vector(*p) for p in points]
    edges, start = [], pts[0]
    for a, b, c in zip(pts, pts[1:], pts[2:], strict=False):
        u, w = (b - a).normalized(), (c - b).normalized()
        half = math.acos(u.dot(w)) / 2
        centre = b + (w - u).normalized() * (bend / math.cos(half))
        first, last = b - u * bend * math.tan(half), b + w * bend * math.tan(half)
        middle = centre + (b - centre).normalized() * bend
        edges += [cq.Edge.makeLine(start, first), cq.Edge.makeThreePointArc(first, middle, last)]
        start = last
    path = cq.Wire.assembleEdges([*edges, cq.Edge.makeLine(start, pts[-1])])
    section = cq.Wire.makeCircle(radius, pts[0], (pts[1] - pts[0]).normalized())
    return cq.Workplane("XY").add(cq.Solid.sweep(section, [], path))


class TestPipeRoutes:
    """Two pipes: A (12 mm) turns twice, B (8 mm) runs straight beside it."""

    A = ((0.0, 0.0, 0.0), (100.0, 0.0, 0.0), (100.0, 80.0, 0.0), (100.0, 80.0, 60.0))
    B = ((0.0, 30.0, 0.0), (60.0, 30.0, 0.0))

    @staticmethod
    def params(**changes: JsonValue) -> dict[str, JsonValue]:
        def pipe(name: str, d: float, ends: list[tuple[list[float], list[float]]]) -> JsonValue:
            return {
                "name": name,
                "diameter_mm": d,
                "ends": [{"point": p, "direction": v} for p, v in ends],
                "straight_mm": 2 * d,
                "min_bend_radius_mm": 1.5 * d,
                "clearance_mm": 5.0,
            }

        a = pipe("A", 12.0, [([0, 0, 0], [1, 0, 0]), ([100, 80, 60], [0, 0, -1])])
        b = pipe("B", 8.0, [([0, 30, 0], [1, 0, 0]), ([60, 30, 0], [-1, 0, 0])])
        return {"pipes": [a, b], "max_total_length_mm": 300.0, **changes}

    def run(
        self, write_step: ShapeWriter, tmp_path: Path, *parts: cq.Workplane, **changes: JsonValue
    ) -> CheckResult:
        compound = cq.Compound.makeCompound([part.val() for part in parts])  # type: ignore[list-item]
        path = write_step(cq.Workplane("XY").add(compound), "pipes.step")
        return PipeRoutes().run(path, tmp_path, self.params(**changes))

    def test_proper_routes_pass(self, write_step: ShapeWriter, tmp_path: Path) -> None:
        result = self.run(write_step, tmp_path, bar(self.A, 6, 18), bar(self.B, 4, 12))
        assert result.passed, result.measured
        assert isinstance(result.measured, dict)
        # Two quarter bends of radius 18 shorten the 240 mm polyline.
        expected = 240 - 2 * (2 - math.pi / 2) * 18 + 60
        assert result.measured["total_length_mm"] == pytest.approx(expected, abs=0.01)

    def test_a_route_modelled_as_a_spline_sweep_passes(
        self, write_step: ShapeWriter, tmp_path: Path
    ) -> None:
        path = cq.Workplane("XY").spline(
            [(0, 0, 0), (20, 0, 0), (100, 80, 40), (100, 80, 60)], tangents=[(1, 0, 0), (0, 0, 1)]
        )
        swept = cq.Workplane("YZ").circle(6).sweep(path)
        result = self.run(write_step, tmp_path, swept, bar(self.B, 4, 12), max_total_length_mm=None)
        assert isinstance(result.measured, dict)
        # A spline is not straight at its ends, so only the port ends may be faulted.
        assert not any("section" in f or "corner" in f for f in result.measured["failures"])  # type: ignore[union-attr]

    @pytest.mark.parametrize(
        ("a", "b", "changes", "reason"),
        [
            ("tight", "ok", {}, "A: bend radius below the minimum"),
            ("mitre", "ok", {}, "A: the centreline has a sharp corner"),
            ("thin", "ok", {}, "A: no single solid fills both port ends"),
            ("necked", "ok", {}, "A: the section is not the pipe's diameter throughout"),
            ("ok", "close", {}, "A and B: closer than 5.0 mm"),
            ("ok", "ok", {"max_total_length_mm": 280.0}, "total length over the limit"),
            ("short", "ok", {}, "A: no single solid fills both port ends"),
        ],
    )
    def test_faults_are_named(
        self,
        write_step: ShapeWriter,
        tmp_path: Path,
        a: str,
        b: str,
        changes: dict[str, JsonValue],
        reason: str,
    ) -> None:
        corner = cq.Workplane("XY").sphere(6).translate((100, 0, 0))
        necked = bar(self.A, 6, 18).cut(
            cq.Workplane("YZ").workplane(offset=40).circle(9).circle(3).extrude(10)
        )
        first = {
            "ok": bar(self.A, 6, 18),
            "tight": bar(self.A, 6, 12),
            "mitre": bar(self.A[:2], 6, 18)
            .union(bar(self.A[1:], 6, 18))
            .union(corner)
            .cut(cq.Workplane("XY").box(30, 30, 30).translate((115, -15, 0)).cut(corner)),
            "thin": bar(self.A, 3, 18),
            "necked": necked,
            "short": bar([self.A[0], (50.0, 0.0, 0.0)], 6, 18),
        }[a]
        second = {
            "ok": bar(self.B, 4, 12),
            "close": bar([(0.0, 14.0, 0.0), (60.0, 14.0, 0.0)], 4, 12),
        }[b]
        params = self.params(**changes)
        if b == "close":
            params["pipes"][1]["ends"] = [  # type: ignore[index,call-overload]
                {"point": [0, 14, 0], "direction": [1, 0, 0]},
                {"point": [60, 14, 0], "direction": [-1, 0, 0]},
            ]
        compound = cq.Compound.makeCompound([first.val(), second.val()])  # type: ignore[list-item]
        path = write_step(cq.Workplane("XY").add(compound), "pipes.step")
        result = PipeRoutes().run(path, tmp_path, params)
        assert not result.passed
        assert isinstance(result.measured, dict)
        assert reason in result.measured["failures"]  # type: ignore[operator]

    def test_one_solid_cannot_serve_two_pipes(
        self, write_step: ShapeWriter, tmp_path: Path
    ) -> None:
        bridge = bar([(30.0, 0.0, 0.0), (30.0, 30.0, 0.0)], 4, 12)
        joined = bar(self.A, 6, 18).union(bar(self.B, 4, 12)).union(bridge)
        result = self.run(write_step, tmp_path, joined, max_total_length_mm=None)
        assert not result.passed
        assert isinstance(result.measured, dict)
        assert "B: shares a solid with A" in result.measured["failures"]  # type: ignore[operator]

    def test_height_limit(self, write_step: ShapeWriter, tmp_path: Path) -> None:
        params = self.params()
        params["pipes"][0]["max_z_mm"] = 50.0  # type: ignore[index,call-overload]
        compound = cq.Compound.makeCompound(
            [bar(self.A, 6, 18).val(), bar(self.B, 4, 12).val()]  # type: ignore[list-item]
        )
        path = write_step(cq.Workplane("XY").add(compound), "pipes.step")
        result = PipeRoutes().run(path, tmp_path, params)
        assert isinstance(result.measured, dict)
        assert result.measured["failures"] == ["A: rises above its height limit"]


class TestVerifierBase:
    def test_names_are_unique_and_registered(self) -> None:
        registry = default_registry()
        assert registry.names() == (
            "bounding_box_within",
            "carries_loads",
            "face_type_counts",
            "hole_axes_aligned",
            "mass_below",
            "material_present",
            "mechanism_sweep",
            "no_interference",
            "pipe_routes",
            "rotation_sweep",
            "solids_do_not_overlap",
            "valid_solid",
            "volume_within",
        )
        assert isinstance(registry.get("valid_solid"), ValidSolid)

    def test_extra_verifier_modules_are_loaded_from_the_environment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "extra_checks.py").write_text(
            "from frontiercad.verifiers.valid_solid import ValidSolid\n\n\n"
            "class Other(ValidSolid):\n"
            "    @property\n"
            "    def name(self) -> str:\n"
            "        return 'other_check'\n\n\n"
            "VERIFIERS = [Other()]\n"
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.setenv("FRONTIERCAD_VERIFIER_MODULES", "extra_checks")
        assert "other_check" in default_registry().names()
        monkeypatch.delenv("FRONTIERCAD_VERIFIER_MODULES")
        assert "other_check" not in default_registry().names()

    def test_registry_rejects_duplicates_and_unknown_names(self) -> None:
        registry = VerifierRegistry([ValidSolid()])
        with pytest.raises(ValueError, match="already registered"):
            registry.register(ValidSolid())
        with pytest.raises(KeyError):
            registry.get("nope")

    @pytest.mark.parametrize(
        "verifier",
        [BoundingBoxWithin(), VolumeWithin(), MassBelow(), HoleAxesAligned(), FaceTypeCounts()],
    )
    def test_unreadable_candidate_is_a_candidate_error(
        self, verifier: Verifier, garbage: Path, tmp_path: Path
    ) -> None:
        with pytest.raises(CandidateError):
            verifier.load_candidate(garbage)

    def test_unknown_params_are_rejected(self, plate: Path, tmp_path: Path) -> None:
        with pytest.raises(ValidationError):
            ValidSolid().run(plate, tmp_path, {"surprise": 1})


class Raises(Verifier):
    @property
    def name(self) -> str:
        return "raises"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        raise RuntimeError("verifier bug")


class Fixed(Verifier):
    def __init__(self, name: str, passed: bool) -> None:
        self._name = name
        self._passed = passed
        self.calls = 0

    @property
    def name(self) -> str:
        return self._name

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        self.calls += 1
        return CheckResult(name=self.name, passed=self._passed, measured=1, expected=1)


def config(*checks: tuple[str, str, bool]) -> GraderConfig:
    return GraderConfig(
        canary=CANARY_STRING,
        checks=tuple(CheckSpec(name=n, verifier=v, hard_gate=h) for n, v, h in checks),
    )


class TestGrader:
    def registry(self) -> tuple[VerifierRegistry, Fixed, Fixed]:
        ok, bad = Fixed("ok", True), Fixed("bad", False)
        return VerifierRegistry([ok, bad, Raises(), ValidSolid(), VolumeWithin()]), ok, bad

    def test_all_gates_pass_scores_one(self, tmp_path: Path) -> None:
        registry, ok, _ = self.registry()
        report = Grader(registry).grade(
            config(("g1", "ok", True), ("g2", "ok", True)), tmp_path / "x.step", tmp_path
        )
        assert isinstance(report, GradeReport)
        assert report.score == 1.0
        assert [r.name for r in report.results] == ["g1", "g2"]
        assert ok.calls == 2
        assert report.scorer_digest == scorer_digest()

    def test_gates_short_circuit_but_every_check_has_a_result(self, tmp_path: Path) -> None:
        registry, ok, bad = self.registry()
        report = Grader(registry).grade(
            config(
                ("g1", "ok", True),
                ("soft", "ok", False),
                ("g2", "bad", True),
                ("g3", "ok", True),
                ("g4", "bad", True),
            ),
            tmp_path / "x.step",
            tmp_path,
        )
        assert report.score == 0.0
        assert [(r.name, r.passed) for r in report.results] == [
            ("g1", True),
            ("soft", True),
            ("g2", False),
            ("g3", False),
            ("g4", False),
        ]
        assert [r.details for r in report.results[3:]] == [SKIPPED, SKIPPED]
        assert ok.calls == 2  # g1 and the soft check; g3 was never run
        assert bad.calls == 1
        assert report.verifier_errors == ()

    def test_soft_checks_do_not_affect_the_score(self, tmp_path: Path) -> None:
        registry, _, _ = self.registry()
        report = Grader(registry).grade(
            config(("gate", "ok", True), ("soft", "bad", False)), tmp_path / "x.step", tmp_path
        )
        assert report.score == 1.0
        assert not report.results[1].passed

    def test_raising_hard_gate_is_a_verifier_error_not_a_failure(self, tmp_path: Path) -> None:
        registry, ok, _ = self.registry()
        report = Grader(registry).grade(
            config(("g1", "raises", True), ("g2", "ok", True)), tmp_path / "x.step", tmp_path
        )
        assert report.score is None
        assert report.verifier_errors == ("g1",)
        assert "verifier error: RuntimeError: verifier bug" in report.results[0].details
        assert report.results[1].details == SKIPPED
        assert ok.calls == 0

    def test_raising_soft_check_keeps_the_score(self, tmp_path: Path) -> None:
        registry, _, _ = self.registry()
        report = Grader(registry).grade(
            config(("gate", "ok", True), ("soft", "raises", False)), tmp_path / "x.step", tmp_path
        )
        assert report.score == 1.0
        assert report.verifier_errors == ("soft",)

    def test_unknown_verifier_and_bad_params_are_verifier_errors(self, tmp_path: Path) -> None:
        registry, _, _ = self.registry()
        report = Grader(registry).grade(config(("gate", "nope", True)), tmp_path / "x", tmp_path)
        assert report.score is None
        assert report.verifier_errors == ("gate",)

    def test_unreadable_candidate_is_a_failed_attempt(self, garbage: Path, tmp_path: Path) -> None:
        registry, _, _ = self.registry()
        spec = CheckSpec(
            name="volume", verifier="volume_within", params={"min_mm3": 1}, hard_gate=True
        )
        report = Grader(registry).grade(
            GraderConfig(canary=CANARY_STRING, checks=(spec,)), garbage, tmp_path
        )
        assert report.score == 0.0
        assert report.verifier_errors == ()
        assert not report.results[0].passed


class TestScorerDigest:
    def test_is_stable_and_covers_verifiers_and_geometry(self) -> None:
        assert scorer_digest() == scorer_digest()
        names = [p.parent.name + "/" + p.name for p in scorer_source_files()]
        assert names == sorted(names)
        assert "verifiers/grader.py" in names
        assert "verifiers/holes.py" in names
        assert "geometry/model.py" in names

    def test_changes_when_a_source_file_changes(self, tmp_path: Path) -> None:
        for package in ("geometry", "verifiers"):
            (tmp_path / package).mkdir()
            (tmp_path / package / "a.py").write_text("x = 1\n")
        before = scorer_digest(tmp_path)
        (tmp_path / "verifiers" / "a.py").write_text("x = 2\n")
        changed = scorer_digest(tmp_path)
        (tmp_path / "verifiers" / "b.py").write_text("")
        assert len({before, changed, scorer_digest(tmp_path)}) == 3

    def test_ignores_line_ending_style(self, tmp_path: Path) -> None:
        for package in ("geometry", "verifiers"):
            (tmp_path / package).mkdir()
        (tmp_path / "verifiers" / "a.py").write_bytes(b"x = 1\ny = 2\n")
        unix = scorer_digest(tmp_path)
        (tmp_path / "verifiers" / "a.py").write_bytes(b"x = 1\r\ny = 2\r\n")
        assert scorer_digest(tmp_path) == unix
