"""``cover_doweled`` on a block case (80 x 60 x 30, z -30 to 0) with a plate cover (z 0 to
12) and two pins 4 x 16 along z: each rule kept, then each broken alone."""

from __future__ import annotations

import cadquery as cq

from frontiercad.geometry.model import SolidModel
from frontiercad_hard.doweled import DowelParams, analyse, find_pins
from frontiercad_hard.gearbox import signature

PARAMS = DowelParams.model_validate({"fixed": "fixed.step", "catalogue": "catalogue.json", "pins": "pins.json",
                                     "shafts": [{"name": "s", "point": [0, 0, 0], "direction": [0, 0, 1], "speed_rpm": 1, "forces": []}]})  # fmt: skip
PIN = {"diameter": 4.0, "length": 16.0}
PLACES = ((-30.0, -20.0), (30.0, 20.0))


def cyl(d: float, z0: float, z1: float, at: tuple[float, float]) -> cq.Workplane:
    return cq.Workplane("XY").workplane(offset=z0).center(*at).circle(d / 2).extrude(z1 - z0)


def case(
    holes: tuple[tuple[float, float], ...] = PLACES, depth: float = 10.0, d: float = 4.0
) -> cq.Workplane:
    body = cq.Workplane("XY").workplane(offset=-30).rect(80, 60).extrude(30)
    for at in holes:
        body = body.cut(cyl(d, -depth, 0, at))
    return body


def cover(
    holes: tuple[tuple[float, float], ...] = PLACES, d: float = 4.0, thick: float = 12.0
) -> cq.Workplane:
    body = cq.Workplane("XY").rect(80, 60).extrude(thick)
    for at in holes:
        body = body.cut(cyl(d, 0, thick, at))
    return body


def pin(
    at: tuple[float, float], z0: float = -8.0, d: float = 4.0, length: float = 16.0
) -> cq.Workplane:
    return cyl(d, z0, z0 + length, at)


def read(
    case_: cq.Workplane,
    cover_: cq.Workplane,
    pins: list[cq.Workplane],
    others: tuple[cq.Workplane, ...] = (),
    data: dict = PIN,
) -> list[str]:
    problems, _measured = analyse([(SolidModel.from_cadquery(p), data) for p in pins], [SolidModel.from_cadquery(case_), SolidModel.from_cadquery(cover_)],
                                 [SolidModel.from_cadquery(o) for o in others], PARAMS)  # fmt: skip
    return problems


def only(problems: list[str], *words: str) -> bool:
    return bool(problems) and all(any(w in text for w in words) for text in problems)


def test_a_sound_pair_passes() -> None:
    assert read(case(), cover(), [pin(at) for at in PLACES]) == []


def test_a_through_hole_open_at_both_ends_passes() -> None:
    assert read(case(depth=30.0), cover(), [pin(at) for at in PLACES]) == []


def test_a_pin_below_the_surface_at_the_limit_of_engagement_passes() -> None:
    assert (
        read(case(), cover(), [pin(at, z0=-10.0) for at in PLACES]) == []
    )  # 10 in the case, 6 in the cover


def test_one_pin_fails_on_the_count() -> None:
    assert only(read(case(), cover(), [pin(PLACES[0])]), "catalogue pins")


def test_three_pins_fail_on_the_count() -> None:
    places = (*PLACES, (0.0, 0.0))
    assert only(read(case(places), cover(places), [pin(at) for at in places]), "catalogue pins")


def test_pins_close_together_fail_on_the_spacing_only() -> None:
    places = ((-30.0, -20.0), (0.0, -20.0))  # 30 apart; the joint is 80 long, so 40 wanted
    assert only(read(case(places), cover(places), [pin(at) for at in places]), "apart")


def test_pins_just_far_enough_apart_pass() -> None:
    places = ((-20.0, -20.0), (20.0, -20.0))
    assert read(case(places), cover(places), [pin(at) for at in places]) == []


def test_short_engagement_fails_on_engagement_only() -> None:
    assert only(
        read(case(depth=12.0), cover(), [pin(at, z0=-11.0) for at in PLACES]), "wanted in each"
    )  # 5 mm in the cover, 6 wanted


def test_a_hole_into_the_oil_space_fails_on_its_end_only() -> None:
    # a chamber under the first pin: the hole runs on into it and its line meets the floor
    chamber = cq.Workplane("XY").workplane(offset=-26).center(-30, -20).rect(12, 12).extrude(12)
    assert only(
        read(case(depth=20.0).cut(chamber), cover(), [pin(at) for at in PLACES]),
        "breaks into a space",
    )


def test_a_chamber_beside_the_pin_fails_on_the_hole_only() -> None:
    chamber = (
        cq.Workplane("XY").workplane(offset=-20).center(-24, -20).rect(8.5, 12).extrude(18)
    )  # opens the hole's side from z -8 to -2
    assert only(
        read(case().cut(chamber), cover(), [pin(at) for at in PLACES]),
        "not a full hole",
        "breaks into a space",
        "partly closed",
    )


def test_a_loose_hole_fails_on_the_hole_only() -> None:
    assert only(
        read(case(d=4.2), cover(d=4.2), [pin(at) for at in PLACES]),
        "not a full hole",
        "on one side of the joint",
    )


def test_a_tight_hole_fails_on_overlap_only() -> None:
    assert only(
        read(case(d=3.8), cover(d=3.8), [pin(at) for at in PLACES]),
        "lie in another part",
        "narrows or ends",
        "neither end",
    )


def test_a_screw_through_the_pin_fails_on_overlap() -> None:
    screw = (
        cq.Workplane("YZ").workplane(offset=-40).center(-20, -4).circle(1.5).extrude(20)
    )  # along x through the first pin, in the case
    problems = read(case().cut(screw), cover(), [pin(at) for at in PLACES], (screw,))
    assert any("lie in another part" in text for text in problems), problems


def test_a_screw_over_the_mouth_fails_on_the_way_in() -> None:
    low = [pin(at, z0=-10.0) for at in PLACES]
    head = cyl(5.5, 13.0, 16.0, PLACES[0])
    assert only(read(case(), cover(), low, (head,)), "another part stands", "neither end")


def test_blind_at_both_ends_fails_because_it_cannot_be_put_in() -> None:
    lid = cq.Workplane("XY").rect(80, 60).extrude(12)
    for at in PLACES:
        lid = lid.cut(cyl(4.0, 0, 8, at))
    assert only(read(case(), lid, [pin(at) for at in PLACES]), "neither end")


def test_a_skew_joint_fails_on_squareness() -> None:
    # the two parts meet on a plane tilted about y; the pins still run along z
    tilt = (
        cq.Workplane("XY")
        .workplane(offset=-40)
        .rect(200, 200)
        .extrude(40)
        .rotate((0, 0, 0), (0, 1, 0), 5)
    )
    whole = cq.Workplane("XY").workplane(offset=-30).rect(80, 60).extrude(42)
    for at in PLACES:
        whole = whole.cut(cyl(4.0, -12, 12, at))
    low, high = whole.intersect(tilt), whole.cut(tilt)
    problems = read(low, high, [pin(at) for at in PLACES])
    assert any("not square" in text for text in problems), problems


def test_a_pin_of_no_catalogue_size_is_not_a_pin() -> None:
    table = {
        "signatures": {"ISO 8734 - 4 x 16": signature(SolidModel.from_cadquery(pin((0.0, 0.0))))}
    }
    solids = [
        SolidModel.from_cadquery(pin(PLACES[0])),
        SolidModel.from_cadquery(pin(PLACES[1], length=17.0)),
        SolidModel.from_cadquery(case()),
    ]
    assert find_pins(solids, table) == {0: "ISO 8734 - 4 x 16"}


# --- after the gaming review and the brief-only audit of 1 Dec ---------------------------------


def xcyl(d: float, x0: float, x1: float, y: float, z: float) -> cq.Workplane:
    return cq.Workplane("YZ").workplane(offset=x0).center(y, z).circle(d / 2).extrude(x1 - x0)


def test_pins_in_a_lug_across_a_side_face_fail() -> None:
    # the review's case: a lug of the cover hangs down the case's -x side; both pins run along x through lug and case, 10 mm apart
    lug = cq.Workplane("XY").workplane(offset=-20).center(-44, 0).rect(8, 20).extrude(20)
    spots = ((-5.0, -10.0), (5.0, -10.0))
    case_, cover_ = case(()), cover(()).union(lug)
    for y, z in spots:
        cover_ = cover_.cut(xcyl(4.0, -48, -40, y, z))
        case_ = case_.cut(xcyl(4.0, -40, -32, y, z))
    problems = read(case_, cover_, [xcyl(4.0, -48, -32, y, z) for y, z in spots])
    assert (
        only(problems, "not square to the joint face", "apart")
        and sum("not square" in text for text in problems) == 2
    ), problems


def test_a_hole_a_little_small_fails() -> None:
    assert only(
        read(case(d=3.92), cover(d=3.92), [pin(at) for at in PLACES]), "lie in another part"
    )


def test_a_hole_a_little_large_fails() -> None:
    assert only(
        read(case(d=4.06), cover(d=4.06), [pin(at) for at in PLACES]),
        "not a full hole",
        "on one side of the joint",
    )


def test_a_narrower_hole_in_front_of_the_pin_fails_on_the_way_in() -> None:
    lid = cq.Workplane("XY").rect(80, 60).extrude(12)
    for at in PLACES:
        lid = lid.cut(cyl(4.0, 0, 9, at)).cut(cyl(3.4, 9, 12, at))
    assert only(
        read(case(), lid, [pin(at) for at in PLACES]),
        "neither end",
        "narrows or ends",
        "partly closed",
    )


def test_a_screw_head_a_little_into_the_way_fails() -> None:
    low = [pin(at, z0=-10.0) for at in PLACES]
    head = cyl(
        5.5, 13.0, 16.0, (PLACES[0][0] + 2.75 + 2.0 - 0.35, PLACES[0][1])
    )  # 0.35 mm into the pin's way
    assert only(read(case(), cover(), low, (head,)), "another part stands", "neither end")


def test_a_drill_point_at_the_bottom_passes() -> None:
    body = case(depth=10.0)
    for at in PLACES:
        cone = cq.Workplane("XY").add(
            cq.Solid.makeCone(2.0, 0.0, 1.2, cq.Vector(at[0], at[1], -10.0), cq.Vector(0, 0, -1))
        )
        body = body.cut(cone)
    assert read(body, cover(), [pin(at) for at in PLACES]) == []


def test_small_chamfers_at_the_joint_and_at_the_mouth_pass() -> None:
    case_, cover_ = case(), cover()
    for at in PLACES:
        case_ = case_.cut(
            cq.Workplane("XY").add(
                cq.Solid.makeCone(2.3, 2.0, 0.3, cq.Vector(at[0], at[1], 0.0), cq.Vector(0, 0, -1))
            )
        )
        cover_ = cover_.cut(
            cq.Workplane("XY").add(
                cq.Solid.makeCone(2.3, 2.0, 0.3, cq.Vector(at[0], at[1], 0.0), cq.Vector(0, 0, 1))
            )
        )
        cover_ = cover_.cut(
            cq.Workplane("XY").add(
                cq.Solid.makeCone(2.4, 2.0, 0.4, cq.Vector(at[0], at[1], 12.0), cq.Vector(0, 0, -1))
            )
        )
    assert (
        read(
            case_,
            cover_,
            [pin(at, z0=-8.0, length=20.0) for at in PLACES],
            data={"diameter": 4.0, "length": 20.0},
        )
        == []
    )  # flush with the cover's top


def test_a_chamfer_of_a_millimetre_at_the_joint_fails() -> None:
    case_ = case()
    for at in PLACES:
        case_ = case_.cut(
            cq.Workplane("XY").add(
                cq.Solid.makeCone(3.0, 2.0, 1.0, cq.Vector(at[0], at[1], 0.0), cq.Vector(0, 0, -1))
            )
        )
    assert only(read(case_, cover(), [pin(at) for at in PLACES]), "not a full hole")


def test_a_counterbore_at_the_mouth_passes() -> None:
    lid = cover()
    for at in PLACES:
        lid = lid.cut(cyl(8.0, 9, 12, at))
    assert read(case(), lid, [pin(at) for at in PLACES]) == []


def test_pins_a_tenth_of_a_degree_off_square_pass_and_half_a_degree_fail() -> None:
    def tilted(angle: float) -> list[str]:
        case_, cover_, pins = case(()), cover(()), []
        for at in PLACES:
            rod = cyl(4.0, -8, 8, at).rotate((at[0], at[1], 0), (at[0], at[1] + 1, 0), angle)
            hole = cyl(4.0, -11, 13, at).rotate((at[0], at[1], 0), (at[0], at[1] + 1, 0), angle)
            case_, cover_ = case_.cut(hole), cover_.cut(hole)
            pins.append(rod)
        return read(case_, cover_, pins)

    assert tilted(0.05) == []
    assert only(tilted(0.5), "not square to the joint face")
