from __future__ import annotations

import math
from pathlib import Path

import cadquery as cq
import pytest

from frontiercad.geometry import (
    SURFACE_TYPES,
    BoundingBox,
    CylinderFace,
    GeometryError,
    SolidModel,
    StepLoadError,
    measure_tube,
)
from tests.conftest import ShapeWriter


def box_with_hole() -> cq.Workplane:
    return cq.Workplane("XY").box(10, 20, 30).faces(">Z").workplane().hole(4)


class TestBoundingBox:
    def test_size(self) -> None:
        assert BoundingBox(min=(0, 0, 0), max=(1, 2, 3)).size == (1, 2, 3)

    def test_within_respects_tolerance(self) -> None:
        outer = BoundingBox(min=(0, 0, 0), max=(10, 10, 10))
        assert BoundingBox(min=(1, 1, 1), max=(9, 9, 9)).within(outer, 0.0)
        over = BoundingBox(min=(0, 0, 0), max=(10.01, 10, 10))
        assert not over.within(outer, 0.001)
        assert over.within(outer, 0.02)


class TestCylinderFace:
    def face(self) -> CylinderFace:
        return CylinderFace(
            origin=(1, 0, 0),
            direction=(0, 0, 1),
            radius=2,
            start=(1, 0, 0),
            end=(1, 0, 10),
            is_hole=True,
        )

    def test_coaxial_axis_has_no_deviation(self) -> None:
        angle, offset = self.face().axis_deviation((1, 0, -5), (0, 0, -1))
        assert angle == pytest.approx(0.0)
        assert offset == pytest.approx(0.0)

    def test_offset_and_angle(self) -> None:
        angle, offset = self.face().axis_deviation((0, 0, 0), (0, 0, 1))
        assert offset == pytest.approx(1.0)
        angle, _ = self.face().axis_deviation((1, 0, 0), (1, 0, 1))
        assert angle == pytest.approx(45.0)

    def test_zero_direction_is_rejected(self) -> None:
        with pytest.raises(GeometryError):
            self.face().axis_deviation((0, 0, 0), (0, 0, 0))


class TestSolidModel:
    def test_measurements_of_a_box(self) -> None:
        model = SolidModel.from_cadquery(cq.Workplane("XY").box(10, 20, 30))
        assert model.volume == pytest.approx(6000.0)
        assert model.surface_area == pytest.approx(2 * (200 + 300 + 600))
        assert model.solid_count == 1
        assert model.is_valid
        assert model.bounding_box.min == pytest.approx((-5, -10, -15))
        assert model.bounding_box.max == pytest.approx((5, 10, 15))
        assert model.centre_of_mass == pytest.approx((0, 0, 0), abs=1e-9)

    def test_face_type_counts(self) -> None:
        counts = SolidModel.from_cadquery(box_with_hole()).face_type_counts()
        assert set(counts) == set(SURFACE_TYPES)
        assert counts["plane"] == 6
        assert counts["cylinder"] == 1

    def test_hole_and_boss_are_told_apart(self) -> None:
        hole = SolidModel.from_cadquery(box_with_hole()).cylinder_faces()
        assert [c.is_hole for c in hole] == [True]
        assert hole[0].radius == pytest.approx(2.0)
        boss = SolidModel.from_cadquery(cq.Workplane("XY").circle(3).extrude(5)).cylinder_faces()
        assert [c.is_hole for c in boss] == [False]

    def test_cylinder_axis_extent(self) -> None:
        (face,) = SolidModel.from_cadquery(box_with_hole()).cylinder_faces()
        assert math.dist(face.start, face.end) == pytest.approx(30.0)
        angle, offset = face.axis_deviation((0, 0, 0), (0, 0, 1))
        assert (angle, offset) == pytest.approx((0.0, 0.0), abs=1e-9)

    def test_contains(self) -> None:
        model = SolidModel.from_cadquery(box_with_hole())
        assert model.contains((4, 0, 0))
        assert not model.contains((0, 0, 0))
        assert not model.contains((50, 0, 0))

    def test_common_volume(self) -> None:
        a = SolidModel.from_cadquery(cq.Workplane("XY").box(10, 10, 10))
        overlapping = SolidModel.from_cadquery(
            cq.Workplane("XY").box(10, 10, 10).translate((5, 0, 0))
        )
        touching = SolidModel.from_cadquery(
            cq.Workplane("XY").box(10, 10, 10).translate((10, 0, 0))
        )
        assert a.common_volume(overlapping) == pytest.approx(500.0)
        assert a.common_volume(touching) == pytest.approx(0.0, abs=1e-6)

    def test_common_volume_of_assemblies_of_touching_solids(self) -> None:
        """Each side holds several solids that touch; only the shafts coincide."""
        shaft = cq.Workplane("XY").circle(4).extrude(30)
        rings = [
            cq.Workplane("XY").workplane(offset=z).circle(11).circle(4).extrude(7) for z in (0, 7)
        ]
        assembly = SolidModel.from_solids([SolidModel.from_cadquery(p) for p in (shaft, *rings)])
        collar = cq.Workplane("XY").workplane(offset=30).circle(9).extrude(5)
        wanted = SolidModel.from_solids([SolidModel.from_cadquery(p) for p in (shaft, collar)])
        assert assembly.common_volume(wanted) == pytest.approx(math.pi * 16 * 30, rel=1e-6)

    def test_triangles(self) -> None:
        vertices, faces = SolidModel.from_cadquery(cq.Workplane("XY").box(1, 1, 1)).triangles()
        assert len(vertices) >= 8
        assert len(faces) >= 12
        assert all(0 <= i < len(vertices) for face in faces for i in face)

    def test_step_round_trip(self, write_step: ShapeWriter) -> None:
        path = write_step(box_with_hole(), "part.step")
        model = SolidModel.from_step(path)
        assert model.volume == pytest.approx(6000 - math.pi * 4 * 30)

    def test_brep_round_trip(self, tmp_path: Path) -> None:
        model = SolidModel.from_cadquery(box_with_hole())
        model.to_brep(tmp_path / "part.brep")
        model.to_step(tmp_path / "part.step")
        assert SolidModel.from_brep(tmp_path / "part.brep").volume == pytest.approx(model.volume)
        assert SolidModel.from_step(tmp_path / "part.step").volume == pytest.approx(model.volume)

    def test_multiple_solids_are_counted(self) -> None:
        two = cq.Workplane("XY").pushPoints([(0, 0), (50, 0)]).box(10, 10, 10)
        model = SolidModel.from_cadquery(two)
        assert model.solid_count == 2
        assert model.volume == pytest.approx(2000.0)

    def test_unreadable_step_raises_step_load_error(self, tmp_path: Path) -> None:
        garbage = tmp_path / "bad.step"
        garbage.write_text("this is not a STEP file")
        with pytest.raises(StepLoadError):
            SolidModel.from_step(garbage)
        with pytest.raises(StepLoadError):
            SolidModel.from_step(tmp_path / "missing.step")

    def test_from_cadquery_rejects_other_objects(self) -> None:
        with pytest.raises(GeometryError):
            SolidModel.from_cadquery("not a shape")
        with pytest.raises(GeometryError):
            SolidModel.from_cadquery(cq.Workplane("XY"))


class TestTubeMeasurement:
    def test_distance_between_solids(self) -> None:
        rod = SolidModel.cylinder((0, 0, 0), (0, 0, 1), 5.0, 40.0)
        other = SolidModel.cylinder((30, 0, 0), (0, 0, 1), 5.0, 40.0)
        assert rod.volume == pytest.approx(math.pi * 25 * 40)
        assert rod.distance(other) == pytest.approx(20.0)
        assert rod.distance(rod) == pytest.approx(0.0)

    def test_a_bent_bar_reports_its_section_and_bend_radius(self) -> None:
        path = cq.Workplane("XZ").lineTo(40, 0).radiusArc((60, 20), -20).lineTo(60, 50)
        bar = SolidModel.from_cadquery(cq.Workplane("YZ").circle(4).sweep(path))
        tube = measure_tube(bar)
        assert tube.section_radius_min == pytest.approx(4.0, abs=1e-6)
        assert tube.section_radius_max == pytest.approx(4.0, abs=1e-6)
        assert tube.min_bend_radius == pytest.approx(20.0, abs=1e-6)
        assert tube.max_kink_deg == pytest.approx(0.0, abs=1e-6)
        assert sorted(round(face.area, 3) for face in tube.flat_faces) == [50.265, 50.265]

    def test_a_straight_bar_has_no_bend_and_a_box_is_not_a_bar(self) -> None:
        rod = measure_tube(SolidModel.cylinder((0, 0, 0), (1, 0, 0), 3.0, 20.0))
        assert rod.min_bend_radius is None
        assert (rod.section_radius_min, rod.section_radius_max) == pytest.approx((3.0, 3.0))
        block = measure_tube(SolidModel.from_cadquery(cq.Workplane("XY").box(10, 10, 10)))
        assert len(block.flat_faces) == 6
        assert block.section_radius_max == 0.0
