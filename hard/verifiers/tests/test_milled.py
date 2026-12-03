"""``milled_from_plate`` on single parts with known answers: blocks 60 x 40 x 20 centred
on the origin, a 6 mm cutter."""

from __future__ import annotations

import cadquery as cq
import pytest

from frontiercad.geometry.model import SolidModel
from frontiercad_hard.milled import MilledParams, analyse

PARAMS = MilledParams.model_validate(
    {
        "fixed": "fixed.step",
        "catalogue": "catalogue.json",
        "shafts": [
            {"name": "s", "point": [0, 0, 0], "direction": [0, 0, 1], "speed_rpm": 1, "forces": []}
        ],
    }
)


def read(part: cq.Workplane) -> dict:
    return analyse(SolidModel.from_cadquery(part), PARAMS)


def ok(found: dict) -> bool:
    return (
        found["unreached_mm3"] <= PARAMS.max_unreached_mm3
        and found["sharp_inside_mm"] + found["tight_radius_mm"] <= PARAMS.max_sharp_inside_mm
    )


def block() -> cq.Workplane:
    return cq.Workplane("XY").box(60, 40, 20)


def pocket(radius: float | None) -> cq.Workplane:
    cut = cq.Workplane("XY").workplane(offset=-5).rect(40, 24).extrude(15)
    if radius:
        cut = cut.edges("|Z").fillet(radius)
    return block().cut(cut)


def test_a_pocket_with_the_cutters_radius_passes() -> None:
    found = read(pocket(3.0))
    assert ok(found) and found["sharp_inside_mm"] == 0 and found["unreached_mm3"] == 0, found


def test_a_pocket_with_a_larger_radius_passes() -> None:
    assert ok(read(pocket(6.0)))


def test_a_square_pocket_fails_on_its_four_corners() -> None:
    found = read(pocket(None))
    assert not ok(found) and found["sharp_inside_mm"] == pytest.approx(60.0, abs=0.5), found


def test_a_pocket_with_corners_of_1_mm_fails() -> None:
    found = read(pocket(1.0))
    assert not ok(found) and found["tight_radius_mm"] == pytest.approx(60.0, abs=0.5), found


def test_a_step_cut_from_the_side_keeps_its_sharp_corner() -> None:
    part = block().cut(
        cq.Workplane("XY").workplane(offset=0).center(20, 0).rect(20, 40).extrude(10)
    )
    found = read(part)
    assert ok(found) and found["sharp_inside_mm"] == 0, found


def test_a_notch_through_the_plate_open_to_the_side_passes() -> None:
    # two walls and a back wall, open at +x and through z: the back corners are floor corners seen along x
    part = block().cut(
        cq.Workplane("XY").workplane(offset=-10).center(20, 0).rect(20, 20).extrude(20)
    )
    assert ok(read(part))


def test_a_round_boss_standing_free_in_a_pocket_passes() -> None:
    part = pocket(3.0).union(cq.Workplane("XY").workplane(offset=-5).circle(4).extrude(15))
    found = read(part)
    assert ok(found) and found["sharp_inside_mm"] == 0, found


def test_a_boss_running_into_a_wall_fails_on_the_valley() -> None:
    part = pocket(3.0).union(
        cq.Workplane("XY").workplane(offset=-5).center(0, 9).circle(5).extrude(15)
    )
    found = read(part)
    assert not ok(found) and found["sharp_inside_mm"] == pytest.approx(30.0, abs=0.5), found


def test_a_boss_blended_into_the_wall_passes() -> None:
    boss = cq.Workplane("XY").workplane(offset=-5).center(0, 9).circle(5).extrude(15)
    air = (
        cq.Workplane("XY")
        .workplane(offset=-5)
        .rect(40, 24)
        .extrude(15)
        .edges("|Z")
        .fillet(3.0)
        .cut(boss)
    )
    wire = air.faces(">Z").wires().val()
    opened = cq.Workplane("XY").add(wire).toPending().offset2D(-3.2).offset2D(3.2).extrude(-15)
    found = read(block().cut(opened))
    assert ok(found) and found["sharp_inside_mm"] == 0, found


def test_a_hollow_behind_other_metal_fails_on_reach() -> None:
    # a T-slot: a 7 mm slot from the top that widens to 20 mm underneath
    part = block().cut(
        cq.Workplane("XY").workplane(offset=2).rect(40, 7).extrude(8).edges("|Z").fillet(3.0)
    )
    part = part.cut(
        cq.Workplane("XY").workplane(offset=-6).rect(40, 20).extrude(8).edges("|Z").fillet(3.0)
    )
    found = read(part)
    assert found["unreached_mm3"] > 2000, found
    assert not ok(found)


def test_a_slot_narrower_than_the_cutter_fails_on_reach() -> None:
    part = block().cut(
        cq.Workplane("XY").workplane(offset=-2).rect(30, 5).extrude(12).edges("|Z").fillet(2.4)
    )
    found = read(part)
    assert found["unreached_mm3"] > 1000, found


def test_a_slot_of_the_cutters_width_passes() -> None:
    part = block().cut(
        cq.Workplane("XY").workplane(offset=-2).rect(30, 6).extrude(12).edges("|Z").fillet(2.99)
    )
    assert ok(read(part)), read(part)


def test_drilled_holes_pass_crossing_ones_too() -> None:
    part = block()
    for x, d in ((-20, 3.3), (-10, 4.2), (0, 5.0), (10, 5.5)):
        part = part.cut(
            cq.Workplane("XY").workplane(offset=-10).center(x, 8).circle(d / 2).extrude(15)
        )
    part = part.cut(
        cq.Workplane("YZ").workplane(offset=-30).center(-8, 0).circle(2.5).extrude(45)
    )  # a cross hole along x
    part = part.cut(
        cq.Workplane("XY").workplane(offset=-10).center(0, -8).circle(2.0).extrude(20)
    )  # down into the cross hole and on
    found = read(part)
    assert ok(found) and found["unreached_mm3"] == 0 and found["sharp_inside_mm"] == 0, found


def test_a_small_hole_with_no_way_in_fails() -> None:
    # a 5 mm hole along x that starts and ends inside pockets cut from above, no line of its axis free
    part = block().cut(
        cq.Workplane("XY")
        .workplane(offset=0)
        .center(-18, 0)
        .rect(8, 12)
        .extrude(10)
        .edges("|Z")
        .fillet(3)
    )
    part = part.cut(
        cq.Workplane("XY")
        .workplane(offset=0)
        .center(18, 0)
        .rect(8, 12)
        .extrude(10)
        .edges("|Z")
        .fillet(3)
    )
    part = part.cut(cq.Workplane("YZ").workplane(offset=-14).center(0, 4).circle(2.5).extrude(28))
    found = read(part)
    assert found["unreached_mm3"] > 300, found


def test_a_bearing_bore_with_its_shoulder_and_relief_passes() -> None:
    part = block().cut(cq.Workplane("XY").workplane(offset=-2).circle(16).extrude(12))
    part = part.cut(cq.Workplane("XY").workplane(offset=-6).circle(13).extrude(4))
    part = part.cut(
        cq.Workplane("XY").workplane(offset=-10).circle(15).extrude(4)
    )  # a seal bore from the other side
    found = read(part)
    assert ok(found) and found["sharp_inside_mm"] == 0, found


def test_a_bay_off_a_round_chamber_passes() -> None:
    # a round chamber and a square bay off it: two inside edges where the bay's walls meet the bore
    part = block().cut(cq.Workplane("XY").workplane(offset=-5).circle(12).extrude(15))
    part = part.cut(
        cq.Workplane("XY")
        .workplane(offset=-5)
        .center(14, 0)
        .rect(16, 10)
        .extrude(15)
        .edges("|Z")
        .fillet(3)
    )
    found = read(part)
    assert ok(found), found  # the bay's walls leave the bore at an outside corner: nothing to make


def test_a_skew_hole_with_a_drill_point_passes() -> None:
    # an 8 mm hole 30 degrees off z, blind, with the cone a drill leaves: neither its end nor its cone is the end mill's work
    drill = (
        cq.Workplane("XY")
        .circle(4)
        .extrude(14)
        .union(
            cq.Workplane("XY")
            .workplane(offset=-2.4)
            .circle(0.01)
            .workplane(offset=2.4)
            .circle(4)
            .loft()
        )
    )
    drill = (
        drill.rotate((0, 0, 0), (1, 0, 0), 180)
        .translate((0, 0, 12))
        .rotate((0, 0, 10), (0, 1, 0), 30)
    )
    found = read(block().cut(drill))
    assert ok(found) and found["sharp_inside_mm"] == 0, found


def test_a_round_chamber_with_a_tight_bay_fails() -> None:
    # a bay whose own corners are square, off a round chamber
    part = block().cut(cq.Workplane("XY").workplane(offset=-5).circle(12).extrude(15))
    part = part.cut(cq.Workplane("XY").workplane(offset=-5).center(14, 0).rect(16, 10).extrude(15))
    found = read(part)
    assert not ok(found) and found["sharp_inside_mm"] == pytest.approx(30.0, abs=0.5), found


# --- after the reviews of 29 Nov 2026 ---------------------------------------------------------


def faceted_pocket(radius: float, per_circle: int) -> cq.Workplane:
    """The 40 x 24 pocket with corners of ``radius`` drawn in straight pieces."""
    import math

    k = per_circle // 4
    points = []
    for (cx, cy), start in (
        ((20 - radius, 12 - radius), 0),
        ((-20 + radius, 12 - radius), 90),
        ((-20 + radius, -12 + radius), 180),
        ((20 - radius, -12 + radius), 270),
    ):
        for i in range(k + 1):
            a = math.radians(start + 90 * i / k)
            points.append((cx + radius * math.cos(a), cy + radius * math.sin(a)))
    return block().cut(cq.Workplane("XY").workplane(offset=-5).polyline(points).close().extrude(15))


@pytest.mark.parametrize("per_circle", [20, 24, 32, 36, 40])
def test_a_rounding_drawn_in_straight_pieces_of_20_degrees_or_less_passes(per_circle: int) -> None:
    found = read(faceted_pocket(4.0, per_circle))
    assert ok(found) and found["sharp_inside_mm"] == 0, found


def test_a_rounding_drawn_in_pieces_of_30_degrees_fails() -> None:
    found = read(faceted_pocket(4.0, 12))
    assert not ok(found) and found["sharp_inside_mm"] > 100, found


def test_outside_chamfers_and_roundings_pass() -> None:
    part = (
        pocket(3.0)
        .edges("|Z")
        .edges(cq.selectors.BoxSelector((-31, -21, -11), (31, 21, 11)))
        .edges("not(%CIRCLE)")
        .fillet(4)
        .faces(">Z")
        .edges("%LINE")
        .chamfer(1.0)
    )
    found = read(part)
    assert ok(found) and found["sharp_inside_mm"] == 0 and found["unreached_mm3"] == 0, found


def test_a_slanted_face_between_floor_and_wall_fails() -> None:
    # neither the end nor the side of a cutter along x, y or z makes it: an inside chamfer down a step
    part = block().cut(
        cq.Workplane("XY").workplane(offset=0).center(20, 0).rect(20, 40).extrude(10)
    )
    part = part.union(
        cq.Workplane("XZ")
        .workplane(offset=-20)
        .polyline([(10, 0), (14, 0), (10, 4)])
        .close()
        .extrude(40)
    )
    found = read(part)
    assert not ok(found) and found["sharp_inside_mm"] == pytest.approx(80.0, abs=1.0), found


def test_a_round_column_between_two_flanges_fails() -> None:
    # the column's wall is cut by the side of a cutter along z, which the flanges stand in the way of
    part = (
        cq.Workplane("XY")
        .box(40, 40, 6)
        .union(cq.Workplane("XY").circle(7).extrude(20))
        .union(cq.Workplane("XY").workplane(offset=17).box(40, 40, 6, centered=(True, True, False)))
    )
    found = read(part)
    assert not ok(found), found


@pytest.mark.parametrize("width, shift", [(1.8, 0.0), (1.8, 0.2), (1.4, 0.0), (1.4, 0.13)])
def test_a_slit_fails_wherever_it_sits(width: float, shift: float) -> None:
    part = block().cut(
        cq.Workplane("XY").workplane(offset=-8).center(0, shift).rect(30, width).extrude(18)
    )
    found = read(part)
    assert found["unreached_mm3"] > 300, found
