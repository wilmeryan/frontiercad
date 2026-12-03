"""Known answers for ``fasteners_drivable``: a housing with one countersunk screw along X
and a disc that is fitted in front of the screw's head after it (as a code wheel is)."""

from __future__ import annotations

from pathlib import Path

import cadquery as cq
import pytest

from conftest import ShapeWriter
from frontiercad_hard.real_assembly import (
    FastenersDrivable,
    Mesh,
    StaysNear,
    ThreadsHold,
    WallsHold,
    driver_run,
    screw_head,
    thin_wall_area,
)

W = cq.Workplane


def along_x(y: float, z: float, radius: float, x0: float, x1: float) -> cq.Workplane:
    return W("YZ").center(y, z).circle(radius).extrude(x1 - x0).translate((x0, 0, 0))


def screw(y: float = 0.0, z: float = 0.0) -> cq.Workplane:
    """Shank from x = 0 to 6 (into the plate at x < 0 is not modelled), head 5.8 across from x = 6 to 8, with a key so it is not round."""
    return (
        along_x(y, z, 1.5, 0, 6)
        .union(along_x(y, z, 2.9, 6, 8))
        .union(W("YZ").center(y, z + 2.2).rect(1, 1).extrude(1).translate((6.5, 0, 0)))
    )


def disc(y: float = 0.0, z: float = 10.0) -> cq.Workplane:
    """Stands 7 mm in front of the head (x from 15 to 16), and covers the screw's axis."""
    return along_x(y, z, 12.0, 15, 16).cut(
        W("YZ").center(y, z + 6).rect(3, 3).extrude(1).translate((15, 0, 0))
    )


def housing(
    extra: cq.Workplane | None = None, screw_at: tuple[float, float] = (0.0, 0.0)
) -> cq.Workplane:
    """A plate behind the screw (x from -4 to 0) with a side wall along +y, and a back plate at x from 30 to 32."""
    body = W("YZ").center(0, 5).rect(60, 50).extrude(4).translate((-4, 0, 0))
    body = body.union(W("YZ").center(28, 5).rect(4, 50).extrude(36).translate((-4, 0, 0)))
    body = body.union(W("YZ").center(0, 5).rect(60, 50).extrude(2).translate((30, 0, 0)))
    if extra is not None:
        body = body.union(extra)
    return body.cut(screw(*screw_at)).cut(disc(screw_at[0], screw_at[1] + 10))


FIXED = [screw(), disc()]
PARAMS = {
    "fixed": "fixed.step",
    "movable": [0, 1],
    "joints": [],
    "screws": [
        {"fixed_index": 0, "tool_radius_mm": 1.16, "free_run_mm": 22.0, "fitted_later": [1]}
    ],
}


def together(parts: list[cq.Workplane]) -> cq.Workplane:
    return W("XY").newObject([solid for part in parts for solid in part.vals()])


@pytest.fixture
def hidden(write_step: ShapeWriter, tmp_path: Path) -> Path:
    write_step(together(FIXED), "fixed.step")
    return tmp_path


def passes(delivery: list[cq.Workplane], write_step: ShapeWriter, hidden: Path) -> bool:
    return (
        FastenersDrivable()
        .run(write_step(together(delivery), "delivery.step"), hidden, PARAMS)
        .passed
    )


def test_the_head_is_found_and_the_run_is_measured_to_the_first_solid() -> None:
    y, z, x, way = screw_head(screw().val())
    assert (round(y, 3), round(z, 3), round(x, 3), way) == (0.0, 0.0, 8.0, 1)
    run, first = driver_run(screw().val(), [disc().val(), housing().val()], 1.16, 25.0)
    assert first == 0 and 6.9 < run < 7.0  # the disc, 7 mm in front of the head
    run, first = driver_run(screw().val(), [housing().val()], 1.16, 25.0)
    assert first == 0 and 21.9 < run < 22.0  # with the disc away: the back plate


def test_the_original_passes_though_a_later_part_stands_in_front_of_the_head(
    write_step: ShapeWriter, hidden: Path
) -> None:
    assert passes([*FIXED, housing()], write_step, hidden)


def test_a_screw_moved_with_what_stands_in_front_of_it_passes(
    write_step: ShapeWriter, hidden: Path
) -> None:
    by = (0, 6.0, 3.0)
    moved = [part.translate(by) for part in FIXED]
    assert passes([*moved, housing(screw_at=(6.0, 3.0))], write_step, hidden)


def test_a_boss_in_front_of_the_head_fails(write_step: ShapeWriter, hidden: Path) -> None:
    boss = along_x(0, 0, 3.0, 10, 14)  # stands 2 mm off the head, held from the side wall
    arm = W("YZ").center(14, 0).rect(28, 3).extrude(4).translate((10, 0, 0))
    assert not passes([*FIXED, housing(boss.union(arm))], write_step, hidden)


def test_a_head_sunk_into_the_wall_fails(write_step: ShapeWriter, hidden: Path) -> None:
    """The screw moved until its head lies in the side wall, which is cut exactly round it: nothing overlaps, and no driver reaches it."""
    by = (0, 26.0, 0.0)
    moved = [part.translate(by) for part in FIXED]
    assert not passes([*moved, housing(screw_at=(26.0, 0.0))], write_step, hidden)


def test_a_little_less_run_is_let_through_and_a_quarter_less_is_not(
    write_step: ShapeWriter, hidden: Path
) -> None:
    pad = lambda thick: along_x(0, 0, 3.0, 30 - thick, 30)  # noqa: E731  on the back plate, facing the head 22 mm away
    assert passes([*FIXED, housing(pad(1.0))], write_step, hidden)
    assert not passes([*FIXED, housing(pad(6.0))], write_step, hidden)


def test_a_wall_put_just_behind_the_part_that_covers_the_head_fails(
    write_step: ShapeWriter, hidden: Path
) -> None:
    """With the disc on, the driver's path looks no worse than before; with the disc away, as when the screw is driven, the wall is in it."""
    wall = W("YZ").center(0, 5).rect(60, 50).extrude(2).translate((18, 0, 0))
    assert not passes([*FIXED, housing(wall)], write_step, hidden)


def threaded(hole_radius: float) -> list[cq.Workplane]:
    """The screw with 5 mm of shank standing in a block (x from -1 to 4) whose hole has the given radius: 1.3 is a thread drawn solid, 1.7 a clearance hole."""
    block = (
        W("YZ")
        .center(0, 0)
        .rect(20, 20)
        .extrude(5)
        .translate((-1, 0, 0))
        .cut(along_x(0, 0, hole_radius, -1, 4))
    )
    return [screw(), disc(), block]


def test_a_screw_left_in_a_clearance_hole_fails_and_a_threaded_one_passes(
    write_step: ShapeWriter, hidden: Path
) -> None:
    params = {
        "fixed": "fixed.step",
        "movable": [0, 1],
        "joints": [],
        "threads": [{"fixed_index": 0, "area_mm2": 37.7}],
    }  # 2 pi 1.5 x 4 mm of shank
    check = ThreadsHold()
    good = check.run(write_step(together(threaded(1.3)), "threaded.step"), hidden, params)
    assert good.passed and 0.9 < good.measured["least_share"] <= 1.1
    assert not check.run(
        write_step(together(threaded(1.7)), "clearance.step"), hidden, params
    ).passed
    half = (
        W("YZ")
        .center(0, 0)
        .rect(20, 20)
        .extrude(2)
        .translate((-1, 0, 0))
        .cut(along_x(0, 0, 1.3, -1, 1))
    )  # only 1 mm of thread left
    assert not check.run(
        write_step(together([screw(), disc(), half]), "short.step"), hidden, params
    ).passed


def test_a_part_moved_away_from_the_part_it_belongs_near_fails(
    write_step: ShapeWriter, hidden: Path
) -> None:
    """The screw (solid 0) has to stay within 12 mm of the disc's centre (solid 1), which is 10 mm from it today."""
    params = {
        "fixed": "fixed.step",
        "movable": [0, 1],
        "joints": [],
        "near": [{"a": 0, "at_a": (0.0, 0.0), "b": 1, "at_b": (0.0, 10.0), "max_mm": 12.0}],
    }
    check = StaysNear()
    assert check.run(write_step(together([*FIXED, housing()]), "as_is.step"), hidden, params).passed
    both = [part.translate((0, 30.0, 5.0)) for part in FIXED]  # moved together: still 10 mm apart
    assert check.run(write_step(together(both), "together.step"), hidden, params).passed
    apart = [FIXED[0].translate((0, 0.0, -4.0)), FIXED[1]]  # 14 mm apart
    assert not check.run(write_step(together(apart), "apart.step"), hidden, params).passed


def test_equal_parts_along_a_run_pass_in_any_order_and_fail_when_a_leg_is_too_long(
    write_step: ShapeWriter, tmp_path: Path
) -> None:
    """Three equal clips between a start (solid 0, a plate that stays) and an end point on it; legs of at most 10, 12 and 8 mm."""
    plate = W("YZ").rect(4, 4).extrude(2)
    clip = W("YZ").rect(2, 3).extrude(1).union(W("YZ").center(0.5, 1.0).circle(0.3).extrude(2))
    parks = [(50.0, 0.0), (50.0, 10.0), (50.0, 20.0)]
    write_step(together([plate, *(clip.translate((0, y, z)) for y, z in parks)]), "fixed.step")
    params = {
        "fixed": "fixed.step",
        "movable": [1, 2, 3],
        "joints": [],
        "routes": [
            {
                "parts": [1, 2, 3],
                "at": parks,
                "start": 0,
                "at_start": (0.0, 0.0),
                "end": 0,
                "at_end": (0.0, 30.0),
                "first_mm": 10.0,
                "step_mm": 12.0,
                "last_mm": 8.0,
            }
        ],
    }
    check = StaysNear()

    def run(places: list[tuple[float, float]], name: str) -> bool:
        return check.run(
            write_step(together([plate, *(clip.translate((0, y, z)) for y, z in places)]), name),
            tmp_path,
            params,
        ).passed

    assert run([(0.0, 8.0), (0.0, 16.0), (0.0, 24.0)], "in_order.step")
    assert run(
        [(0.0, 24.0), (0.0, 8.0), (0.0, 16.0)], "any_order.step"
    )  # which clip is which does not matter
    assert not run([(0.0, 8.0), (0.0, 16.0), (0.0, 21.0)], "last_far.step")  # 9 mm from the end
    assert not run([(0.0, 5.0), (0.0, 10.0), (0.0, 24.0)], "gap.step")  # 14 mm between two clips
    assert not run(parks, "left.step")


def block(slot_to: float | None = None, rib_at: float = 10.0) -> cq.Workplane:
    """A 40 x 30 x 10 block with a thin rib standing on it (0.6 mm thick, 8 x 5: a thin feature of the original). ``slot_to``: a slot 3 mm
    wide cut from the +y side to within that much of the -y face along the whole depth, leaving a wall that thin."""
    body = (
        W("XY")
        .box(40, 30, 10, centered=False)
        .union(W("XY").box(0.6, 8, 5, centered=False).translate((rib_at, 4, 10)))
    )
    if slot_to is not None:
        body = body.cut(
            W("XY").box(3, 30 - slot_to, 10, centered=False).translate((25, slot_to, 0))
        )
    return body


def test_a_wall_cut_to_a_foil_fails_and_a_thin_feature_moved_does_not(
    write_step: ShapeWriter, tmp_path: Path
) -> None:
    from frontiercad.geometry.model import SolidModel

    write_step(W("XY").box(1, 1, 1).translate((100, 100, 100)), "fixed.step")
    write_step(block(), "original.step")
    today = thin_wall_area(Mesh(SolidModel(block().val())), 1.0)
    assert 70 < today < 110  # both faces of the rib, 2 x 8 x 5, and its edges
    params = {
        "fixed": "fixed.step",
        "movable": [],
        "joints": [],
        "original": "original.step",
        "min_wall_mm": 1.0,
        "thin_area_mm2": round(today, 1),
        "max_added_mm2": 15.0,
    }
    check = WallsHold()

    def passes(shape: cq.Workplane, name: str) -> bool:
        fixed = W("XY").box(1, 1, 1).translate((100, 100, 100))
        return check.run(
            write_step(W("XY").newObject([*fixed.vals(), *shape.vals()]), name), tmp_path, params
        ).passed

    assert passes(block(), "as_is.step")
    assert passes(block(rib_at=30.0), "rib_moved.step")  # the same thin rib at another place
    assert passes(block(slot_to=2.0), "slot_thick.step")  # a slot that leaves 2 mm
    assert not passes(
        block(slot_to=0.3), "slot_foil.step"
    )  # a slot that leaves 0.3 mm over 3 x 10 mm


def test_surface_beside_a_screw_is_not_counted_as_thin_wall() -> None:
    """The edge of a countersink is a feather by nature. With the screw named, the thin surface next to it is left out; a foil elsewhere still counts."""
    from frontiercad.geometry.model import SolidModel

    sunk = (
        W("YZ")
        .center(0, 0)
        .rect(30, 30)
        .extrude(2)
        .translate((6, 0, 0))
        .cut(
            W("YZ")
            .center(0, 0)
            .circle(1.5)
            .workplane(offset=2)
            .circle(3.4)
            .loft()
            .translate((6, 0, 0))
        )
    )
    cone = (
        W("YZ").center(0, 0).circle(1.5).workplane(offset=2).circle(3.4).loft().translate((6, 0, 0))
    )  # the head that fills the countersink
    body, head = Mesh(SolidModel(sunk.val())), Mesh(SolidModel(cone.val()))
    everything = thin_wall_area(body, 0.8)
    without = thin_wall_area(body, 0.8, [head], 0.75)
    assert everything > 5.0  # the cone's edge at the plate's face
    assert without < 0.2 * everything


def test_a_groove_no_tool_along_x_reaches_fails_and_one_cut_through_to_the_split_passes(
    write_step: ShapeWriter, tmp_path: Path
) -> None:
    """A box shell along x (two plates and a wall, split at x = 10): a groove in the wall's inner face that stops short of the split is an
    undercut; the same groove carried through to the split is not; nor is a pocket open to the outside."""
    from frontiercad_hard.real_assembly import ReleasesAlongX

    def shell(groove: tuple[float, float] | None = None, pocket: bool = False) -> cq.Workplane:
        body = (
            W("YZ")
            .rect(40, 40)
            .extrude(20)
            .cut(W("YZ").rect(34, 34).extrude(16).translate((2, 0, 0)))
        )  # plates 2 mm at x 0..2 and 18..20, wall 3 mm
        if groove is not None:  # 1.5 mm into the +y wall, 10 mm long in z, over this stretch of x
            body = body.cut(
                W("YZ")
                .center(17.75, 0)
                .rect(1.5, 10)
                .extrude(groove[1] - groove[0])
                .translate((groove[0], 0, 0))
            )
        if pocket:  # a blind pocket in the outer face of the front plate
            body = body.cut(W("YZ").center(0, 0).rect(8, 8).extrude(1).translate((19, 0, 0)))
        return body

    fixed = W("XY").box(1, 1, 1).translate((100, 100, 100))
    write_step(fixed, "fixed.step")
    write_step(shell(), "original.step")
    params = {
        "fixed": "fixed.step",
        "movable": [],
        "joints": [],
        "original": "original.step",
        "split_x": 10.0,
        "max_added_mm2": 10.0,
    }
    check = ReleasesAlongX()

    def result(body: cq.Workplane, name: str):  # noqa: ANN202
        return check.run(
            write_step(W("XY").newObject([*fixed.vals(), *body.vals()]), name), tmp_path, params
        )

    assert result(shell(), "as_is.step").passed
    stopped = result(
        shell(groove=(4.0, 8.0)), "groove_short.step"
    )  # stops 2 mm short of the split and 2 mm short of the plate
    assert not stopped.passed and stopped.measured["added_mm2"] > 30.0
    assert result(shell(groove=(4.0, 10.0)), "groove_to_split.step").passed
    assert result(shell(groove=(2.0, 18.0)), "groove_full.step").passed
    assert result(shell(pocket=True), "pocket_outside.step").passed


def test_a_slot_narrower_than_the_tools_steel_fails_and_a_wide_one_or_two_walls_run_together_pass(
    write_step: ShapeWriter, tmp_path: Path
) -> None:
    """A box shell with a rib standing beside its wall. With 0.4 mm of air between rib and wall the two faces look at each other across a
    slot no tool steel survives in; with 1.5 mm they do not; nor when the rib is run into the wall (no gap at all). A crescent between
    two round walls that touch, tapering to nothing, fails too."""
    from frontiercad_hard.real_assembly import NoNarrowSlots

    def shell(rib_gap: float | None = None, round_walls: bool = False) -> cq.Workplane:
        body = (
            W("YZ")
            .rect(40, 40)
            .extrude(12)
            .cut(W("YZ").rect(34, 34).extrude(10).translate((2, 0, 0)))
        )  # a tray: plate 2 mm, wall 3 mm, open at x = 12
        if (
            rib_gap is not None
        ):  # a rib 2 mm thick and 20 mm long, 8 mm high, this far from the +y wall's inner face (y = 17)
            body = body.union(
                W("YZ").center(17.0 - rib_gap - 1.0, 0).rect(2, 20).extrude(8).translate((2, 0, 0))
            )
        if round_walls:  # two rings 2 mm thick standing on the plate, touching along one line
            for y in (-7.0, 7.0):
                body = body.union(
                    W("YZ").center(y, 0).circle(7.0).circle(5.0).extrude(8).translate((2, 0, 0))
                )
        return body

    fixed = W("XY").box(1, 1, 1).translate((100, 100, 100))
    write_step(fixed, "fixed.step")
    write_step(shell(), "original.step")
    params = {
        "fixed": "fixed.step",
        "movable": [],
        "joints": [],
        "original": "original.step",
        "gap_mm": 0.8,
        "max_added_mm2": 10.0,
    }
    check = NoNarrowSlots()

    def result(body: cq.Workplane, name: str):  # noqa: ANN202
        return check.run(
            write_step(W("XY").newObject([*fixed.vals(), *body.vals()]), name), tmp_path, params
        )

    assert result(shell(), "as_is.step").passed
    narrow = result(shell(rib_gap=0.4), "rib_narrow.step")
    assert (
        not narrow.passed and 250.0 < narrow.measured["added_mm2"] < 400.0
    )  # both faces of a slot 20 mm by 8 mm: about 320 mm2
    assert result(shell(rib_gap=1.5), "rib_wide.step").passed
    assert result(shell(rib_gap=0.0), "rib_joined.step").passed
    crescent = result(shell(round_walls=True), "rings_touching.step")
    assert not crescent.passed and crescent.measured["added_mm2"] > 20.0


def _tray(extra: cq.Workplane | None = None, cut: cq.Workplane | None = None) -> cq.Workplane:
    """A moulded tray open at x = 12: floor 2 mm, walls 3 mm with 2 degrees of draft inside and out."""
    outer = W("YZ").rect(40, 40).extrude(12, taper=2.0)
    inner = W("YZ").workplane(offset=2).rect(33.2, 33.2).extrude(10, taper=-2.0)
    body = outer.cut(inner)
    if extra is not None:
        body = body.union(extra)
    if cut is not None:
        body = body.cut(cut)
    return body


def test_one_tool_release_fails_a_pocket_closed_both_ways_and_passes_one_carried_to_the_rim(
    write_step: ShapeWriter, tmp_path: Path
) -> None:
    """A tray from one tool opening along x. A pocket in the wall's inner face with wall left above and below it along x is an undercut;
    the same pocket carried to the open rim is not; a window through the floor is not."""
    from frontiercad_hard.real_assembly import ReleasesFromOneTool

    fixed = W("XY").box(1, 1, 1).translate((100, 100, 100))
    write_step(fixed, "fixed.step")
    write_step(_tray(), "original.step")
    params = {
        "fixed": "fixed.step",
        "movable": [],
        "joints": [],
        "original": "original.step",
        "max_added_mm2": 5.0,
    }
    check = ReleasesFromOneTool()

    def result(body: cq.Workplane, name: str):  # noqa: ANN202
        return check.run(
            write_step(W("XY").newObject([*fixed.vals(), *body.vals()]), name), tmp_path, params
        )

    def pocket(
        x0: float, x1: float
    ) -> cq.Workplane:  # 1.5 mm into the +y wall from inside, 10 mm long in z
        return W("YZ").center(17.0, 0).rect(3.0, 10).extrude(x1 - x0).translate((x0, 0, 0))

    assert result(_tray(), "as_is.step").passed
    closed = result(_tray(cut=pocket(5.0, 8.0)), "pocket_closed.step")
    assert not closed.passed and closed.measured["added_mm2"] > 30.0
    assert result(_tray(cut=pocket(5.0, 13.0)), "pocket_to_rim.step").passed
    assert result(
        _tray(cut=W("YZ").rect(8, 8).extrude(3).translate((-0.5, 0, 0))), "window_in_floor.step"
    ).passed
    side_hole = result(
        _tray(cut=W("XZ").center(6, 0).circle(2).extrude(30)), "hole_through_wall.step"
    )  # a round hole through the -y wall
    assert not side_hole.passed


def test_new_walls_without_draft_fail_and_tapered_ones_or_small_bores_pass(
    write_step: ShapeWriter, tmp_path: Path
) -> None:
    """On the drafted tray: a boss extruded straight is new wall without draft; the same boss tapered 1 degree is not; a straight pilot
    bore of 1.4 mm radius is let through; the untouched tray has nothing new."""
    from frontiercad_hard.real_assembly import WallsDrafted

    fixed = W("XY").box(1, 1, 1).translate((100, 100, 100))
    write_step(fixed, "fixed.step")
    write_step(_tray(), "original.step")
    params = {
        "fixed": "fixed.step",
        "movable": [],
        "joints": [],
        "original": "original.step",
        "min_draft_deg": 0.45,
        "straight_bore_radius_mm": 1.5,
        "max_undrafted_mm2": 5.0,
    }
    check = WallsDrafted()

    def result(body: cq.Workplane, name: str):  # noqa: ANN202
        return check.run(
            write_step(W("XY").newObject([*fixed.vals(), *body.vals()]), name), tmp_path, params
        )

    def boss(taper: float) -> cq.Workplane:  # 6 mm across, 8 mm high, standing on the floor
        return W("YZ").workplane(offset=1).center(5, 5).circle(3).extrude(9, taper=taper)

    assert result(_tray(), "as_is.step").measured["undrafted_new_wall_mm2"] < 0.5
    straight = result(_tray(extra=boss(0.0)), "boss_straight.step")
    assert not straight.passed and straight.measured["undrafted_new_wall_mm2"] > 100.0
    assert result(_tray(extra=boss(1.0)), "boss_tapered.step").passed
    assert result(
        _tray(extra=boss(1.0), cut=W("YZ").workplane(offset=4).center(5, 5).circle(1.4).extrude(8)),
        "boss_with_bore.step",
    ).passed
    square_pocket = result(
        _tray(cut=W("YZ").workplane(offset=1).center(-8, -8).rect(6, 6).extrude(3)),
        "pocket_straight.step",
    )  # 1 mm into the floor
    assert not square_pocket.passed
