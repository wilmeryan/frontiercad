from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import cadquery as cq
import pytest
from pydantic import JsonValue, ValidationError

from conftest import ShapeWriter
from frontiercad.verifiers import CheckResult
from frontiercad_hard.milling import Millable


class TestMillable:
    """Blocks 40 x 30 x 20 centred on the origin, a 6 mm cutter."""

    DOWN, UP, ALONG_Y = [0, 0, -1], [0, 0, 1], [0, 1, 0]

    def run(
        self,
        write_step: ShapeWriter,
        tmp_path: Path,
        part: cq.Workplane,
        directions: list[list[int]],
        setups: int = 1,
    ) -> CheckResult:
        params: dict[str, JsonValue] = {
            "tool_diameter_mm": 6.0,
            "max_setups": setups,
            "directions": directions,  # type: ignore[dict-item]
        }
        return Millable().run(write_step(part, "part.step"), tmp_path, params)

    @staticmethod
    def block() -> cq.Workplane:
        return cq.Workplane("XY").box(40, 30, 20)

    def test_a_square_pocket_is_cut_from_above(
        self, write_step: ShapeWriter, tmp_path: Path
    ) -> None:
        pocket = self.block().faces(">Z").workplane().rect(20, 12).cutBlind(-8)
        result = self.run(write_step, tmp_path, pocket, [self.DOWN, self.UP])
        # The sharp corners of the pocket are too small to count.
        assert result.passed, result.measured
        assert result.measured["setups"] == [[0.0, 0.0, -1.0]]  # type: ignore[index,call-overload]
        assert not self.run(write_step, tmp_path, pocket, [self.UP]).passed

    def test_a_sealed_cavity_cannot_be_cut(self, write_step: ShapeWriter, tmp_path: Path) -> None:
        hollow = self.block().cut(cq.Workplane("XY").box(20, 12, 8))
        result = self.run(
            write_step, tmp_path, hollow, [self.DOWN, self.UP, self.ALONG_Y], setups=3
        )
        assert not result.passed
        assert result.measured["uncut_mm3"] == pytest.approx(20 * 12 * 8, rel=0.05)  # type: ignore[index,call-overload]

    def test_an_undercut_needs_a_setup_from_the_side(
        self, write_step: ShapeWriter, tmp_path: Path
    ) -> None:
        # A T-slot along y: a 8 mm neck from the top opening into a 20 mm wide chamber.
        slot = self.block().cut(cq.Workplane("XY").box(8, 30, 10).translate((0, 0, 5)))
        slot = slot.cut(cq.Workplane("XY").box(20, 30, 8).translate((0, 0, -2)))
        assert not self.run(write_step, tmp_path, slot, [self.DOWN]).passed
        assert not self.run(write_step, tmp_path, slot, [self.DOWN, self.UP], setups=2).passed
        assert self.run(write_step, tmp_path, slot, [self.DOWN, self.ALONG_Y], setups=2).passed
        # ... and that setup does not fit in a budget of one.
        result = self.run(write_step, tmp_path, slot, [self.DOWN, [1, 0, 0]], setups=1)
        assert not result.passed

    @pytest.mark.parametrize(("width", "millable"), [(3.0, False), (5.0, False), (7.0, True)])
    def test_a_slot_must_be_as_wide_as_the_cutter(
        self, write_step: ShapeWriter, tmp_path: Path, width: float, millable: bool
    ) -> None:
        slot = self.block().faces(">Z").workplane().rect(width, 30).cutBlind(-10)
        assert self.run(write_step, tmp_path, slot, [self.DOWN]).passed is millable

    def test_a_cross_hole_needs_its_own_direction(
        self, write_step: ShapeWriter, tmp_path: Path
    ) -> None:
        drilled = self.block().faces(">Y").workplane().hole(10)
        assert not self.run(write_step, tmp_path, drilled, [self.DOWN, self.UP], setups=2).passed
        assert self.run(write_step, tmp_path, drilled, [self.ALONG_Y]).passed

    def test_a_sloped_face_is_cut_from_above_and_an_overhang_is_not(
        self, write_step: ShapeWriter, tmp_path: Path
    ) -> None:
        wedge = (
            cq.Workplane("XZ")
            .polyline([(-20, -10), (20, -10), (20, 10), (0, 10)])
            .close()
            .extrude(30)
        )
        assert self.run(write_step, tmp_path, wedge, [self.DOWN]).passed
        assert not self.run(write_step, tmp_path, wedge, [self.UP]).passed

    def test_directions_must_lie_along_an_axis(
        self, write_step: ShapeWriter, tmp_path: Path
    ) -> None:
        with pytest.raises(ValidationError):
            self.run(write_step, tmp_path, self.block(), [[1, 1, 0]])


def test_rework_starts_from_the_part_on_the_shelf(write_step: ShapeWriter, tmp_path: Path) -> None:
    """An L-shaped part on the shelf gets a pocket. From the block it would need the L
    cut as well; from the L only the pocket, and the pocket has to be reachable."""
    block = cq.Workplane("XY").box(40, 30, 20)
    shelf = block.cut(
        cq.Workplane("XY").box(20, 30, 10).translate((10, 0, 5))
    )  # step open to +z and +x
    cq.exporters.export(shelf, str(tmp_path / "shelf.step"))
    pocket = cq.Workplane("XY").box(10, 10, 6).translate((-10, 0, 7))  # open to +z only
    side = (
        cq.Workplane("XY").box(10, 30, 6).translate((-15, 0, -7))
    )  # a slot open to -x, +y and -y, in the underside half

    def run(part: cq.Workplane, directions: list[list[int]], **more: JsonValue) -> CheckResult:
        params: dict[str, JsonValue] = {
            "tool_diameter_mm": 6.0,
            "max_setups": 1,
            "directions": directions,
            **more,
        }  # type: ignore[dict-item]
        return Millable().run(write_step(part, "part.step"), tmp_path, params)

    down, from_y = [0, 0, -1], [0, 1, 0]
    assert run(shelf, [down], stock="shelf.step").measured["uncut_mm3"] == 0.0  # type: ignore[index,call-overload]
    assert run(shelf.cut(pocket), [down], stock="shelf.step").passed
    assert not run(
        shelf.cut(pocket), [from_y], stock="shelf.step"
    ).passed  # the pocket is closed to y
    assert run(shelf.cut(side), [from_y], stock="shelf.step").passed
    assert not run(
        shelf.cut(side), [down], stock="shelf.step"
    ).passed  # the slot is under an overhang
    # From a block the step itself has to be cut as well, which y alone can do but the pocket cannot.
    assert not run(shelf.cut(pocket), [from_y]).passed


class TestLoopholes:
    """Hollows that the sliver rule and the grid must not let through. A 60 x 40 x 30 block, cut from above."""

    SETUP: ClassVar[dict[str, JsonValue]] = {
        "tool_diameter_mm": 6.0,
        "max_setups": 1,
        "directions": [[0, 0, -1]],
    }  # type: ignore[dict-item]
    STRICT: ClassVar[dict[str, JsonValue]] = {**SETUP, "sliver_reach_mm": 1.5, "min_wall_mm": 1.5}

    @staticmethod
    def block() -> cq.Workplane:
        return cq.Workplane("XY").box(60, 40, 30, centered=False)

    def slitted(self) -> cq.Workplane:
        """Five slits 1.5 mm wide and 20 mm deep, open at the top: no 6 mm cutter gets in."""
        part = self.block()
        for i in range(5):
            part = part.cut(
                cq.Workplane("XY").box(1.5, 30, 20, centered=False).translate((10 + 9.0 * i, 5, 10))
            )
        return part

    def test_slits_narrower_than_the_cutter_pass_the_plain_sliver_rule_and_fail_the_strict_one(
        self, write_step: ShapeWriter, tmp_path: Path
    ) -> None:
        path = write_step(self.slitted(), "slits.step")
        assert Millable().run(path, tmp_path, self.SETUP).passed
        strict = Millable().run(path, tmp_path, self.STRICT)
        assert not strict.passed
        # 5 x 1.5 x 30 x 20 = 4500 mm^3, less the top 1.5 mm that counts as corner leftover.
        assert 3500 < strict.measured["uncut_mm3"] < 4500  # type: ignore[index,operator]

    def test_a_square_pocket_still_passes_the_strict_rule(
        self, write_step: ShapeWriter, tmp_path: Path
    ) -> None:
        pocket = self.block().cut(
            cq.Workplane("XY").box(30, 20, 20, centered=False).translate((15, 10, 10))
        )
        result = Millable().run(write_step(pocket, "pocket.step"), tmp_path, self.STRICT)
        assert result.passed, result.measured
        assert result.measured["thin_fraction"] == 0.0  # type: ignore[index]

    def test_a_skin_too_thin_for_the_grid_is_caught_as_a_thin_wall(
        self, write_step: ShapeWriter, tmp_path: Path
    ) -> None:
        """A pocket closed by a 0.2 mm lid with a small vent in it: the lid lies between the grid's
        sample points, so the grid cuts straight through it."""
        hollow = self.block().cut(
            cq.Workplane("XY").box(20, 20, 14.8, centered=False).translate((20, 10, 15))
        )
        vented = hollow.cut(cq.Workplane("XY").box(2, 2, 2, centered=False).translate((29, 19, 29)))
        path = write_step(vented, "lid.step")
        assert Millable().run(path, tmp_path, self.SETUP).passed
        strict = Millable().run(path, tmp_path, self.STRICT)
        assert not strict.passed
        assert strict.measured["thin_fraction"] > 0.02  # type: ignore[index,operator]
