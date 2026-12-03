"""Known answers for the checks on moved solids: a small drive of two shafts in a plate,
joined by a belt. All shafts lie along X, as the generator leaves a real assembly."""

from __future__ import annotations

from pathlib import Path

import cadquery as cq
import pytest

from conftest import ShapeWriter
from frontiercad.verifiers.base import Verifier
from frontiercad_hard.real_assembly import (
    JointsHold,
    NoNewOverlap,
    PartsUnchanged,
    ReworkIsLocal,
    RunningClearance,
    StillSeated,
)

W = cq.Workplane
A, B = (0.0, 0.0), (40.0, 0.0)  # (y, z) of the two shafts


def along_x(y: float, z: float, radius: float, x0: float, x1: float) -> cq.Workplane:
    return W("YZ").center(y, z).circle(radius).extrude(x1 - x0).translate((x0, 0, 0))


def plate(holes: list[tuple[float, float]]) -> cq.Workplane:
    """x from 0 to 6, with a 3 mm bore for each shaft and an off-centre notch."""
    body = W("YZ").center(20, 5).rect(90, 50).extrude(6)
    for y, z in holes:
        body = body.cut(along_x(y, z, 3.0, 0, 6))
    return body.cut(W("YZ").center(55, 25).rect(10, 6).extrude(6))


def shaft(at: tuple[float, float]) -> cq.Workplane:
    """A 3 mm shaft seated in the plate, with a key so that it is not round."""
    return along_x(*at, 3.0, 0, 16).union(
        W("YZ").center(at[0], at[1] + 3.5).rect(2, 2).extrude(4).translate((10, 0, 0))
    )


def wheel(at: tuple[float, float], radius: float) -> cq.Workplane:
    return (
        along_x(*at, radius, 9, 13)
        .cut(along_x(*at, 3.0, 9, 13))
        .cut(W("YZ").center(at[0], at[1] + 3.5).rect(2, 2).extrude(4).translate((9, 0, 0)))
    )


def belt() -> cq.Workplane:
    """A band round both wheels (5 mm at A, 8 mm at B), 1 mm thick, x from 9.5 to 12.5."""
    outer = W("YZ").polyline([(A[0], -6), (B[0], -9), (B[0], 9), (A[0], 6)]).close().extrude(3)
    outer = outer.union(W("YZ").center(*A).circle(6).extrude(3)).union(
        W("YZ").center(*B).circle(9).extrude(3)
    )
    inner = W("YZ").polyline([(A[0], -5), (B[0], -8), (B[0], 8), (A[0], 5)]).close().extrude(3)
    inner = inner.union(W("YZ").center(*A).circle(5).extrude(3)).union(
        W("YZ").center(*B).circle(8).extrude(3)
    )
    return outer.cut(inner).translate((9.5, 0, 0))


# Fixed solids in file order: 0 shaft A, 1 wheel A, 2 shaft B, 3 wheel B, 4 belt.
FIXED = [shaft(A), wheel(A, 5.0), shaft(B), wheel(B, 8.0), belt()]
LAYOUT = {
    "fixed": "fixed.step",
    "movable": [0, 1, 4],
    "joints": [
        {"a": 0, "b": 1, "at": A},
        {"a": 0, "b": 1, "at": (A[0], A[1] + 3.5)},
        {"a": 4, "b": 1, "at": A},
        {"a": 4, "at": B},
    ],
}


def turned(part: cq.Workplane, degrees: float, about: tuple[float, float] = B) -> cq.Workplane:
    return part.rotate((0, *about), (1, *about), degrees)


def swung(degrees: float) -> tuple[list[cq.Workplane], tuple[float, float]]:
    """Shaft A, its wheel and the belt swung about shaft B; and where A lands."""
    moved = [
        turned(FIXED[0], degrees),
        turned(FIXED[1], degrees),
        FIXED[2],
        FIXED[3],
        turned(FIXED[4], degrees),
    ]
    spot = (
        W("YZ").center(*A).circle(0.1).extrude(1).rotate((0, *B), (1, *B), degrees).val().Center()
    )
    return moved, (spot.y, spot.z)


def together(parts: list[cq.Workplane]) -> cq.Workplane:
    return W("XY").newObject([solid for part in parts for solid in part.vals()])


@pytest.fixture
def hidden(write_step: ShapeWriter, tmp_path: Path) -> Path:
    write_step(together(FIXED), "fixed.step")
    write_step(plate([A, B]), "plate.step")
    return tmp_path


def run(
    check: Verifier,
    delivery: list[cq.Workplane],
    write_step: ShapeWriter,
    hidden: Path,
    **more: object,
) -> bool:
    path = write_step(together(delivery), "delivery.step")
    result = check.run(path, hidden, {**LAYOUT, **more})
    return result.passed


ONE = {"changed_solids": [1, 1]}


def test_solids_swung_about_a_shaft_are_found_and_their_joints_hold(
    write_step: ShapeWriter, hidden: Path
) -> None:
    moved, a_now = swung(25.0)
    delivery = [*moved, plate([a_now, B])]
    assert run(PartsUnchanged(), delivery, write_step, hidden, **ONE)
    assert run(JointsHold(), delivery, write_step, hidden)
    assert run(NoNewOverlap(), delivery, write_step, hidden)


def test_a_wheel_turned_on_its_own_shaft_still_holds(write_step: ShapeWriter, hidden: Path) -> None:
    """The belt joint is one point, so the wheel under it may turn; the key joint is two,
    so wheel and shaft must turn together."""
    both = [turned(FIXED[0], 40.0, A), turned(FIXED[1], 40.0, A), *FIXED[2:], plate([A, B])]
    assert run(JointsHold(), both, write_step, hidden)
    wheel_only = [FIXED[0], turned(FIXED[1], 40.0, A), *FIXED[2:], plate([A, B])]
    assert run(PartsUnchanged(), wheel_only, write_step, hidden, **ONE)
    assert run(JointsHold(), wheel_only, write_step, hidden) is False


def test_a_shaft_moved_without_its_belt_breaks_a_joint(
    write_step: ShapeWriter, hidden: Path
) -> None:
    moved, a_now = swung(25.0)
    delivery = [moved[0], moved[1], FIXED[2], FIXED[3], FIXED[4], plate([a_now, B])]
    assert run(PartsUnchanged(), delivery, write_step, hidden, **ONE)
    assert run(JointsHold(), delivery, write_step, hidden) is False


def test_a_belt_slid_off_its_fixed_shaft_breaks_a_joint(
    write_step: ShapeWriter, hidden: Path
) -> None:
    slid = [part.translate((0, 3, 0)) for part in (FIXED[0], FIXED[1], FIXED[4])]
    delivery = [slid[0], slid[1], FIXED[2], FIXED[3], slid[2], plate([(3.0, 0.0), B])]
    assert run(JointsHold(), delivery, write_step, hidden) is False


@pytest.mark.parametrize(
    "tampered",
    [
        pytest.param(wheel(A, 4.9).translate((0, 5, 0)), id="moved and turned down 0.1 mm"),
        pytest.param(wheel(A, 5.0).translate((0.05, 5, 0)), id="moved and shifted along the shaft"),
        pytest.param(
            wheel(A, 5.0).cut(along_x(0, -3.5, 0.6, 9, 13)).translate((0, 5, 0)),
            id="moved and drilled",
        ),
    ],
)
def test_a_movable_solid_may_not_be_reshaped(
    tampered: cq.Workplane, write_step: ShapeWriter, hidden: Path
) -> None:
    delivery = [FIXED[0], tampered, *FIXED[2:], plate([A, B])]
    assert run(PartsUnchanged(), delivery, write_step, hidden, **ONE) is False


def test_a_solid_that_is_not_movable_may_not_move(write_step: ShapeWriter, hidden: Path) -> None:
    delivery = [*FIXED[:3], turned(FIXED[3], 10.0, B), FIXED[4], plate([A, B])]
    assert run(PartsUnchanged(), delivery, write_step, hidden, **ONE) is False


def test_a_target_says_where_a_point_must_land(write_step: ShapeWriter, hidden: Path) -> None:
    moved, a_now = swung(25.0)  # A lands near (3.7, -16.9)
    delivery = [*moved, plate([a_now, B])]
    inside = {"a": 0, "at": A, "lo": (0.0, -30.0), "hi": (10.0, -10.0)}
    outside = {"a": 0, "at": A, "lo": (0.0, -10.0), "hi": (10.0, 10.0)}
    assert run(JointsHold(), delivery, write_step, hidden, targets=[inside])
    assert run(JointsHold(), delivery, write_step, hidden, targets=[outside]) is False


def test_a_moved_solid_may_not_enter_one_that_stays(write_step: ShapeWriter, hidden: Path) -> None:
    post = along_x(8.0, -22.0, 2.0, 6, 14)  # stands where the swung wheel will be
    write_step(together([*FIXED, post]), "fixed.step")
    moved, a_now = swung(25.0)
    assert run(NoNewOverlap(), [*moved, post, plate([a_now, B])], write_step, hidden) is False
    assert run(NoNewOverlap(), [*FIXED, post, plate([A, B])], write_step, hidden)


SEATS = {
    "seats": [{"fixed_index": 0, "area_mm2": 113.1}, {"fixed_index": 2, "area_mm2": 113.1}]
}  # 2 pi 3 x 6


def test_a_moved_shaft_needs_its_seat_again(write_step: ShapeWriter, hidden: Path) -> None:
    moved, a_now = swung(-25.0)  # A lands near (3.7, 16.9), well inside the plate
    assert run(StillSeated(), [*FIXED, plate([A, B])], write_step, hidden, **SEATS)
    assert run(StillSeated(), [*moved, plate([a_now, B])], write_step, hidden, **SEATS)
    slot = plate([B]).cut(
        W("YZ").center(2, 8).rect(14, 26).extrude(6)
    )  # a window where both bores were
    assert run(StillSeated(), [*moved, slot], write_step, hidden, **SEATS) is False


def test_a_seat_in_a_foil_does_not_count(write_step: ShapeWriter, hidden: Path) -> None:
    moved, a_now = swung(-25.0)
    ring = along_x(*a_now, 3.2, 0, 6).cut(
        along_x(*a_now, 3.0, 0, 6)
    )  # a 0.2 mm sleeve in a wide window
    foil = (
        plate([B])
        .cut(along_x(*a_now, 6.0, 0, 6))
        .union(ring)
        .union(W("YZ").center(a_now[0], a_now[1] + 4.6).rect(0.4, 3).extrude(6))
    )
    assert run(StillSeated(), [*moved, foil], write_step, hidden, **SEATS) is False


def test_a_turning_part_keeps_its_gap(write_step: ShapeWriter, hidden: Path) -> None:
    running = {
        "running": [{"fixed_index": 1, "min_gap_mm": 1.0}]
    }  # wheel A: its face is 3 mm off the plate
    assert run(RunningClearance(), [*FIXED, plate([A, B])], write_step, hidden, **running)
    boss = plate([A, B]).union(
        along_x(0, -4.2, 0.7, 6, 8.5)
    )  # a boss 0.5 mm under the wheel's face
    assert run(RunningClearance(), [*FIXED, boss], write_step, hidden, **running) is False


LOCAL = {"original": "plate.step", "reach_mm": 6.0, "volume_ratio": [0.97, 1.03]}


def test_the_plate_may_change_only_near_what_moved(write_step: ShapeWriter, hidden: Path) -> None:
    moved, a_now = swung(25.0)
    assert run(ReworkIsLocal(), [*moved, plate([a_now, B])], write_step, hidden, **LOCAL)
    lightened = plate([a_now, B]).cut(along_x(60, 20, 4.0, 0, 6))  # a hole far from the move
    assert run(ReworkIsLocal(), [*moved, lightened], write_step, hidden, **LOCAL) is False
    grown = plate([a_now, B]).union(
        W("YZ").center(20, -22).rect(20, 6).extrude(6)
    )  # past the original box
    assert run(ReworkIsLocal(), [*moved, grown], write_step, hidden, **LOCAL) is False
    hollowed = plate([a_now, B]).cut(
        W("YZ").center(8, -8).rect(20, 20).extrude(6).cut(along_x(*a_now, 4.0, 0, 6))
    )
    assert (
        run(ReworkIsLocal(), [*moved, hollowed], write_step, hidden, **LOCAL) is False
    )  # too much taken out
