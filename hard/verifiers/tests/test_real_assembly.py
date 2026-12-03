"""Known answers for the real-assembly checks: a sound delivery passes, and each way of
making room by touching what was not to be touched fails on the check meant for it."""

from __future__ import annotations

from pathlib import Path

import cadquery as cq
import pytest
from frontiercad_hard.real_assembly import NoNewOverlap, PartsUnchanged

from conftest import ShapeWriter

W = cq.Workplane


def plate() -> cq.Workplane:
    """A base plate with two bolt holes and an off-centre notch (so it has no symmetry)."""
    body = W("XY").box(100, 60, 8, centered=(True, True, False))
    body = body.faces(">Z").workplane().pushPoints([(-30, 0), (30, 0)]).hole(5.5)
    return body.cut(W("XY").box(10, 6, 8, centered=(True, True, False)).translate((40, 20, 0)))


def bearing() -> cq.Workplane:
    return W("XY").circle(11).circle(4).extrude(7).translate((0, 0, 8))


def screw(x: float) -> cq.Workplane:
    return (
        W("XY")
        .circle(2.5)
        .extrude(20)
        .translate((x, 0, 14))
        .union(W("XY").circle(4.25).extrude(5).translate((x, 0, 34)))
    )


def bracket(dz: float = 0.0, dy: float = 0.0) -> cq.Workplane:
    """The part that may change: sits on the plate at z = 8, beside the bearing."""
    return W("XY").box(90, 14, 6, centered=(True, True, False)).translate((0, 20 + dy, 8 + dz))


FIXED = [plate(), bearing(), screw(-30), screw(30)]
UNCHANGED = {"fixed": "fixed.step", "changed_solids": [1, 1]}
OVERLAP = {"fixed": "fixed.step"}


def together(parts: list[cq.Workplane]) -> cq.Workplane:
    return W("XY").newObject([solid for part in parts for solid in part.vals()])


@pytest.fixture
def hidden(write_step: ShapeWriter, tmp_path: Path) -> Path:
    write_step(together(FIXED), "fixed.step")
    return tmp_path


def both(
    delivery: list[cq.Workplane], write_step: ShapeWriter, hidden: Path, overlap: dict | None = None
) -> tuple[bool, bool]:
    path = write_step(together(delivery), "delivery.step")
    return (
        PartsUnchanged().run(path, hidden, UNCHANGED).passed,
        NoNewOverlap().run(path, hidden, overlap or OVERLAP).passed,
    )


def test_a_sound_delivery_passes_in_any_order(write_step: ShapeWriter, hidden: Path) -> None:
    assert both([*FIXED, bracket()], write_step, hidden) == (True, True)
    assert both([bracket(), *reversed(FIXED)], write_step, hidden) == (True, True)


def test_the_input_read_back_and_written_again_still_matches(
    write_step: ShapeWriter, hidden: Path
) -> None:
    first = write_step(together([*FIXED, bracket()]), "first.step")
    again = write_step(W("XY").newObject(cq.importers.importStep(str(first)).vals()), "again.step")
    assert PartsUnchanged().run(again, hidden, UNCHANGED).passed


@pytest.mark.parametrize(
    "tampered",
    [
        pytest.param([plate(), bearing(), screw(-30)], id="a screw left out"),
        pytest.param(
            [plate(), bearing().translate((0, 0.05, 0)), screw(-30), screw(30)],
            id="bearing moved 0.05 mm",
        ),
        pytest.param(
            [
                plate(),
                W("XY").circle(10.9).circle(4).extrude(7).translate((0, 0, 8)),
                screw(-30),
                screw(30),
            ],
            id="bearing turned down 0.1 mm",
        ),
        pytest.param(
            [plate().faces(">Z").edges("|Y").chamfer(0.3), bearing(), screw(-30), screw(30)],
            id="plate chamfered",
        ),
        pytest.param(
            [plate().mirror("XZ"), bearing(), screw(-30), screw(30)],
            id="notch moved to the other side: same volume, area and box",
        ),
        pytest.param(
            [plate().union(bearing()), screw(-30), screw(30)], id="two fixed parts merged"
        ),
    ],
)
def test_touching_a_fixed_part_fails(
    tampered: list[cq.Workplane], write_step: ShapeWriter, hidden: Path
) -> None:
    unchanged, _ = both([*tampered, bracket()], write_step, hidden)
    assert unchanged is False


def test_the_number_of_changed_solids_is_held(write_step: ShapeWriter, hidden: Path) -> None:
    assert both(FIXED, write_step, hidden)[0] is False  # the changeable part left out
    two = [bracket(), bracket(dy=-40)]
    assert both([*FIXED, *two], write_step, hidden)[0] is False  # one part delivered as two


def test_a_changed_part_may_touch_but_not_enter(write_step: ShapeWriter, hidden: Path) -> None:
    assert both([*FIXED, bracket(dz=0.0)], write_step, hidden)[1] is True  # resting on the plate
    assert (
        both([*FIXED, bracket(dz=-0.5)], write_step, hidden)[1] is False
    )  # half a millimetre into it
    assert (
        both([*FIXED, bracket(dy=-12)], write_step, hidden)[1] is False
    )  # pushed into the bearing


def test_an_allowance_covers_one_fixed_solid_up_to_its_depth_and_area(
    write_step: ShapeWriter, hidden: Path
) -> None:
    # Sunk 0.5 mm into the plate (index 0). The shared slab is 90 x 14 x 0.5 less the notch:
    # its skin is about 2 x 1200 for the two large faces plus 104 for the rim, 2500 mm^2.
    sunk = [*FIXED, bracket(dz=-0.5)]

    def allowing(index: int, depth: float, area: float) -> bool:
        allowed = [{"fixed_index": index, "max_depth_mm": depth, "max_area_mm2": area}]
        return both(sunk, write_step, hidden, {"fixed": "fixed.step", "allowed": allowed})[1]

    assert allowing(0, 0.55, 2700) is True
    assert allowing(0, 0.55, 2300) is False  # more area than allowed
    assert allowing(0, 0.4, 2700) is False  # deeper than allowed
    assert allowing(1, 0.55, 2700) is False  # the allowance is for another solid


def test_a_thin_part_through_a_thin_plate_is_seen(write_step: ShapeWriter, hidden: Path) -> None:
    """No corner of either solid is inside the other; only their faces cross."""
    blade = W("XY").box(1, 30, 30, centered=(True, True, False)).translate((0, 20, -10))
    path = write_step(together([*FIXED, blade]), "delivery.step")
    assert NoNewOverlap().run(path, hidden, OVERLAP).passed is False


def test_a_shaft_in_a_hole_of_its_own_size_is_touching(
    write_step: ShapeWriter, hidden: Path
) -> None:
    """Two meshes of one cylinder do not agree exactly; that must not read as overlap."""
    shaft = W("XY").circle(4).extrude(20).translate((0, 0, 8)).rotate((0, 0, 0), (0, 0, 1), 7.3)
    path = write_step(together([*FIXED, shaft]), "delivery.step")
    assert NoNewOverlap().run(path, hidden, OVERLAP).passed is True
    fat = (
        W("XY").circle(4.1).extrude(20).translate((0, 0, 8))
    )  # 0.1 mm of interference with the bearing
    path = write_step(together([*FIXED, fat]), "fat.step")
    assert NoNewOverlap().run(path, hidden, OVERLAP).passed is False


def test_changed_parts_may_not_enter_each_other(write_step: ShapeWriter, hidden: Path) -> None:
    path = write_step(together([*FIXED, bracket(), bracket(dy=5)]), "delivery.step")
    assert NoNewOverlap().run(path, hidden, OVERLAP).passed is False


def test_repeated_parts_match_after_one_copy_has_been_meshed(
    write_step: ShapeWriter, tmp_path: Path
) -> None:
    """Six copies of one screw, as a real assembly has them. Found on the ODRI biped: the
    untouched original failed because a copy's bounding box moved once another was meshed."""
    one = screw(0).val()
    copies = [one.moved(cq.Location(cq.Vector(12.0 * i, 3.0 * i, 0))) for i in range(6)]
    one.tessellate(0.05, 0.3)
    fixed = W("XY").newObject(copies)
    write_step(fixed, "fixed.step")
    path = write_step(W("XY").newObject([*copies, bracket().val()]), "delivery.step")
    result = PartsUnchanged().run(path, tmp_path, UNCHANGED)
    assert result.passed, result.details
    moved = [*copies[:5], copies[5].moved(cq.Location(cq.Vector(0, 0.05, 0))), bracket().val()]
    assert (
        PartsUnchanged()
        .run(write_step(W("XY").newObject(moved), "moved.step"), tmp_path, UNCHANGED)
        .passed
        is False
    )
