"""Part writer of the catalogue extract in catalogue.md: tables and geometry.

Every part is drawn about the z axis:

- a bearing, seal or retaining ring lies from z = 0 to its width;
- a screw has the underside of its head at z = 0 and its shank towards -z;
- a screw plug has the underside of its collar at z = 0 and its thread towards -z;
- a parallel pin lies from z = 0 to its length.

    python catalogue.py --catalogue                     print the catalogue extract
    python catalogue.py "<designation>" <file.step>     write one part
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import cadquery as cq

T = TypeVar("T")


class UnknownPart(KeyError):
    """The designation is not in the catalogue."""


@dataclass(frozen=True)
class Bearing:
    """A single-row deep-groove ball bearing (ISO 15 boundary dimensions)."""

    designation: str
    bore_mm: float
    outside_mm: float
    width_mm: float
    corner_mm: float
    dynamic_kn: float
    static_kn: float

    @property
    def shoulder_mm(self) -> float:
        """Height of shoulder the corner radius needs, on the shaft and in the housing."""
        return SHOULDER_FOR_CORNER[self.corner_mm]

    @property
    def shaft_shoulder_min_mm(self) -> float:
        return self.bore_mm + 2 * self.shoulder_mm

    @property
    def housing_shoulder_max_mm(self) -> float:
        return self.outside_mm - 2 * self.shoulder_mm


@dataclass(frozen=True)
class Screw:
    """A hexagon socket head cap screw, ISO 4762, with its ISO 273 medium clearance hole
    and its counterbore."""

    size: str
    thread_mm: float
    pitch_mm: float
    head_mm: float
    head_height_mm: float
    key_mm: float
    clearance_hole_mm: float
    counterbore_mm: float


@dataclass(frozen=True)
class Seal:
    """A radial shaft seal, ISO 6194-1: shaft, housing bore, width."""

    shaft_mm: float
    bore_mm: float
    width_mm: float

    @property
    def designation(self) -> str:
        return f"SEAL {self.shaft_mm:g}x{self.bore_mm:g}x{self.width_mm:g}"


@dataclass(frozen=True)
class ShaftRing:
    """A retaining ring for a shaft, DIN 471, with its groove."""

    shaft_mm: float
    thickness_mm: float
    groove_mm: float
    groove_width_mm: float
    radial_mm: float

    @property
    def designation(self) -> str:
        return f"DIN 471 {self.shaft_mm:g}"


@dataclass(frozen=True)
class Plug:
    """A hexagon socket screw plug with collar, DIN 908, fine thread."""

    size: str
    thread_mm: float
    thread_length_mm: float
    collar_mm: float
    collar_height_mm: float
    key_mm: float

    @property
    def designation(self) -> str:
        return f"DIN 908 {self.size}"


# Corner radius of the bearing against the shoulder height it needs.
SHOULDER_FOR_CORNER = {0.3: 1.0, 0.6: 1.6, 1.0: 2.8, 1.1: 3.5, 1.5: 4.5}

BEARINGS = {
    b.designation: b
    for b in (
        Bearing("6000", 10, 26, 8, 0.3, 4.75, 1.96),
        Bearing("6001", 12, 28, 8, 0.3, 5.40, 2.36),
        Bearing("6002", 15, 32, 9, 0.3, 5.85, 2.85),
        Bearing("6003", 17, 35, 10, 0.3, 6.37, 3.25),
        Bearing("6004", 20, 42, 12, 0.6, 9.95, 5.00),
        Bearing("6005", 25, 47, 12, 0.6, 11.9, 6.55),
        Bearing("6006", 30, 55, 13, 1.0, 13.8, 8.30),
        Bearing("6007", 35, 62, 14, 1.0, 16.8, 10.2),
        Bearing("6008", 40, 68, 15, 1.0, 17.8, 11.6),
        Bearing("6200", 10, 30, 9, 0.6, 5.40, 2.36),
        Bearing("6201", 12, 32, 10, 0.6, 7.28, 3.10),
        Bearing("6202", 15, 35, 11, 0.6, 8.06, 3.75),
        Bearing("6203", 17, 40, 12, 0.6, 9.95, 4.75),
        Bearing("6204", 20, 47, 14, 1.0, 13.5, 6.55),
        Bearing("6205", 25, 52, 15, 1.0, 14.8, 7.80),
        Bearing("6206", 30, 62, 16, 1.0, 20.3, 11.2),
        Bearing("6207", 35, 72, 17, 1.1, 27.0, 15.3),
        Bearing("6208", 40, 80, 18, 1.1, 32.5, 19.0),
        Bearing("6300", 10, 35, 11, 0.6, 8.52, 3.40),
        Bearing("6301", 12, 37, 12, 1.0, 10.1, 4.15),
        Bearing("6302", 15, 42, 13, 1.0, 11.9, 5.40),
        Bearing("6303", 17, 47, 14, 1.0, 14.3, 6.55),
        Bearing("6304", 20, 52, 15, 1.1, 16.8, 7.80),
        Bearing("6305", 25, 62, 17, 1.1, 23.4, 11.6),
        Bearing("6306", 30, 72, 19, 1.1, 29.6, 16.0),
        Bearing("6307", 35, 80, 21, 1.5, 35.1, 19.0),
        Bearing("6308", 40, 90, 23, 1.5, 42.3, 24.0),
    )
}

SCREWS = {
    s.size: s
    for s in (
        Screw("M3", 3, 0.5, 5.5, 3, 2.5, 3.4, 6.5),
        Screw("M4", 4, 0.7, 7.0, 4, 3.0, 4.5, 8.0),
        Screw("M5", 5, 0.8, 8.5, 5, 4.0, 5.5, 10.0),
        Screw("M6", 6, 1.0, 10.0, 6, 5.0, 6.6, 11.0),
        Screw("M8", 8, 1.25, 13.0, 8, 6.0, 9.0, 15.0),
        Screw("M10", 10, 1.5, 16.0, 10, 8.0, 11.0, 18.0),
    )
}
SCREW_LENGTHS = (6, 8, 10, 12, 16, 20, 25, 30, 35, 40, 45, 50, 55, 60, 70, 80)

SEALS = {
    s.designation: s
    for s in (
        Seal(shaft, bore, 7)
        for shaft, bores in (
            (10, (19, 22)),
            (12, (22, 24)),
            (15, (26, 30)),
            (17, (28, 30)),
            (20, (30, 35, 40)),
            (25, (35, 40, 47)),
            (30, (40, 42, 47, 52)),
            (35, (47, 50, 52)),
            (40, (52, 55, 62)),
        )
        for bore in bores
    )
}

PLUGS = {
    p.designation: p
    for p in (
        Plug("M10x1", 10, 8, 14, 3, 5),
        Plug("M12x1.5", 12, 12, 17, 3, 6),
        Plug("M14x1.5", 14, 12, 19, 3, 6),
        Plug("M16x1.5", 16, 12, 21, 3, 8),
    )
}
@dataclass(frozen=True)
class Pin:
    """A parallel pin, hardened, ISO 8734 type A, tolerance m6."""

    diameter_mm: float
    length_mm: float

    @property
    def designation(self) -> str:
        return f"ISO 8734 {self.diameter_mm:g}x{self.length_mm:g}"


PINS = {p.designation: p for p in (Pin(d, length) for d in (4, 5, 6) for length in (16, 20, 24, 30, 40))}

SHAFT_RINGS = {
    r.designation: r
    for r in (
        ShaftRing(15, 1.0, 14.3, 1.1, 2.2),
        ShaftRing(17, 1.0, 16.2, 1.1, 2.3),
        ShaftRing(20, 1.2, 19.0, 1.3, 2.6),
        ShaftRing(25, 1.2, 23.9, 1.3, 3.0),
        ShaftRing(30, 1.5, 28.6, 1.6, 3.5),
        ShaftRing(35, 1.5, 33.0, 1.6, 3.9),
        ShaftRing(40, 1.75, 37.5, 1.85, 4.4),
    )
}
RING_GAP_MM = 2.0  # the opening of a retaining ring as drawn

_SCREW = re.compile(r"ISO 4762 (M\d+)x(\d+)$")


def rating_life_hours(dynamic_kn: float, load_n: float, speed_rpm: float) -> float:
    """Basic rating life of a ball bearing under a steady radial load (ISO 281):
    (C / P) cubed million turns, in hours at the stated speed."""
    turns = 1e6 * (dynamic_kn * 1000.0 / load_n) ** 3
    return turns / (60.0 * speed_rpm)


def _ring(inside_mm: float, outside_mm: float, width_mm: float) -> cq.Workplane:
    return cq.Workplane("XY").circle(outside_mm / 2).circle(inside_mm / 2).extrude(width_mm)


def bearing(designation: str) -> cq.Workplane:
    """The bearing as one ring with its corner radii."""
    b = _find(BEARINGS, designation)
    return _ring(b.bore_mm, b.outside_mm, b.width_mm).edges("%CIRCLE").fillet(b.corner_mm)


def screw(designation: str) -> cq.Workplane:
    """The screw, thread drawn as a plain cylinder at nominal diameter."""
    size, length = parse_screw(designation)
    head = (
        cq.Workplane("XY")
        .circle(size.head_mm / 2)
        .extrude(size.head_height_mm)
        .faces(">Z")
        .workplane()
        .polygon(6, size.key_mm / math.cos(math.pi / 6))
        .cutBlind(-size.head_height_mm / 2)
    )
    return head.union(cq.Workplane("XY").circle(size.thread_mm / 2).extrude(-length))


def parse_screw(designation: str) -> tuple[Screw, float]:
    match = _SCREW.match(designation)
    if match is None or match[1] not in SCREWS or int(match[2]) not in SCREW_LENGTHS:
        raise UnknownPart(designation)
    return SCREWS[match[1]], float(match[2])


def seal(designation: str) -> cq.Workplane:
    s = _find(SEALS, designation)
    return _ring(s.shaft_mm, s.bore_mm, s.width_mm)


def plug(designation: str) -> cq.Workplane:
    """The plug, thread drawn as a plain cylinder at nominal diameter."""
    p = _find(PLUGS, designation)
    collar = (
        cq.Workplane("XY")
        .circle(p.collar_mm / 2)
        .extrude(p.collar_height_mm)
        .faces(">Z")
        .workplane()
        .polygon(6, p.key_mm / math.cos(math.pi / 6))
        .cutBlind(-p.collar_height_mm / 2)
    )
    return collar.union(cq.Workplane("XY").circle(p.thread_mm / 2).extrude(-p.thread_length_mm))

def pin(designation: str) -> cq.Workplane:
    """The pin as a plain cylinder at nominal size."""
    p = _find(PINS, designation)
    return cq.Workplane("XY").circle(p.diameter_mm / 2).extrude(p.length_mm)


def shaft_ring(designation: str) -> cq.Workplane:
    """The ring seated in its groove: an open ring from the groove diameter outwards."""
    r = _find(SHAFT_RINGS, designation)
    outside = r.groove_mm + 2 * r.radial_mm
    gap = cq.Workplane("XY").box(outside, RING_GAP_MM, r.thickness_mm, centered=(False, True, False))
    return _ring(r.groove_mm, outside, r.thickness_mm).cut(gap)


def part(designation: str) -> cq.Workplane:
    """Any catalogue part by its designation."""
    if designation in BEARINGS:
        return bearing(designation)
    if designation in SEALS:
        return seal(designation)
    if designation in PLUGS:
        return plug(designation)
    if designation in PINS:
        return pin(designation)
    if designation in SHAFT_RINGS:
        return shaft_ring(designation)
    return screw(designation)


def designations() -> list[str]:
    screws = [f"ISO 4762 {size}x{length}" for size in SCREWS for length in SCREW_LENGTHS]
    return [*BEARINGS, *SEALS, *PLUGS, *PINS, *SHAFT_RINGS, *screws]


def _find(table: dict[str, T], designation: str) -> T:
    if designation not in table:
        raise UnknownPart(designation)
    return table[designation]


def _table(head: tuple[str, ...], rows: list[tuple[object, ...]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(f"{cell:g}" if isinstance(cell, float | int) else str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def catalogue_markdown() -> str:
    """The catalogue extract handed to the agent. Every number a check uses is in it."""
    bearings = _table(
        ("Designation", "d", "D", "B", "r min", "C, kN", "C0, kN", "Shaft shoulder min", "Housing shoulder max"),
        [
            (b.designation, b.bore_mm, b.outside_mm, b.width_mm, b.corner_mm, b.dynamic_kn, b.static_kn, b.shaft_shoulder_min_mm, b.housing_shoulder_max_mm)
            for b in BEARINGS.values()
        ],
    )
    screws = _table(
        ("Size", "Thread d", "Pitch", "Head dk", "Head k", "Key s", "Clearance hole", "Counterbore"),
        [(s.size, s.thread_mm, s.pitch_mm, s.head_mm, s.head_height_mm, s.key_mm, s.clearance_hole_mm, s.counterbore_mm) for s in SCREWS.values()],
    )
    seals = _table(("Designation", "Shaft d1", "Housing bore D", "Width b"), [(s.designation, s.shaft_mm, s.bore_mm, s.width_mm) for s in SEALS.values()])
    plugs = _table(
        ("Designation", "Thread d", "Thread length", "Collar d", "Collar height", "Key s"),
        [(p.designation, p.thread_mm, p.thread_length_mm, p.collar_mm, p.collar_height_mm, p.key_mm) for p in PLUGS.values()],
    )
    rings = _table(
        ("Designation", "Shaft d1", "Thickness s", "Groove d2", "Groove width m", "Radial width b"),
        [(r.designation, r.shaft_mm, r.thickness_mm, r.groove_mm, r.groove_width_mm, r.radial_mm) for r in SHAFT_RINGS.values()],
    )
    return "\n\n".join(
        (
            "# Catalogue extract\n\nAll dimensions in millimetres. Parts are supplied as drawn by the part writer, at nominal size.",
            "## Deep-groove ball bearings, single row (boundary dimensions to ISO 15)\n\n"
            "Basic rating life to ISO 281: (C / P) cubed million turns, P the radial load. "
            "The shaft shoulder is at least, and the housing shoulder at most, the diameter given.\n\n" + bearings,
            "## Hexagon socket head cap screws, ISO 4762\n\n"
            "Designation `ISO 4762 M5x16`: size and length under the head. Lengths: "
            + ", ".join(str(n) for n in SCREW_LENGTHS)
            + ". Clearance holes to ISO 273, medium series.\n\n"
            + screws,
            "## Radial shaft seals, ISO 6194-1\n\n" + seals,
            "## Hexagon socket screw plugs with collar, DIN 908\n\n" + plugs,
            '## Parallel pins, hardened, ISO 8734\n\nDesignation `ISO 8734 5x20`: diameter and length. Type A, diameter to tolerance m6, for a reamed hole H7. Diameters: 4, 5, 6. Lengths, for each diameter: 16, 20, 24, 30, 40. Drawn as a plain cylinder at nominal size.',
            "## Retaining rings for shafts, DIN 471\n\n" + rings,
        )
    )


def main(argv: list[str]) -> None:
    if argv == ["--catalogue"]:
        print(catalogue_markdown())
        return
    if len(argv) != 2:
        raise SystemExit(__doc__)
    cq.exporters.export(part(argv[0]), str(Path(argv[1])))


if __name__ == "__main__":
    main(sys.argv[1:])
