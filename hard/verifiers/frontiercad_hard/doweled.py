"""``cover_doweled``: the cover of a screwed-together gear unit is located on the case by
two parallel pins (DG-07 6.2, issue 6, in task ``reducer-range-doweled``).

The other checks of the unit (``gearbox.py``, ``milled.py``) do not know a pin: a solid
that is neither a given part nor one of their catalogue parts is a custom part to them.
So the task hands them the model without its pins (``without_pins``), and everything about
the pins is read here, on the whole model:

* how many pins there are, and that each is a catalogue pin (by shape, as every catalogue
  part is told: volume, area and principal moments);
* each pin lies wholly in a hole of its own diameter in the case and the cover (the two
  largest custom parts), with at least a stated number of diameters of its length in
  each, and crosses the joint squarely;
* a pin shares no space with any other part;
* at each end the hole stops in the metal or comes out of the unit with a straight way
  on along its axis clear of every other part of the unit; at least one end comes out
  (the holes are drilled and reamed through both parts together, and the pin driven in);
* the two pins stand apart by at least a stated share of the joint face's longer side.

Everything is measured on the solids themselves (point in solid), never on a mesh.
"""

from __future__ import annotations

import json
import math
import tempfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, JsonValue

from frontiercad.geometry.model import SolidModel
from frontiercad.tasks.models import FileName
from frontiercad.verifiers.base import CandidateError, CheckResult, Verifier
from frontiercad_hard.fabricated import flat_faces
from frontiercad_hard.gearbox import SAME_PART, SceneParams, _pose, load_scene, signature

Array = NDArray[np.float64]

SQUARE = 1.5e-6  # 1 - |cos| of 0.1 degree: a pin stands square to the joint within that
REACH_MM = 5.0  # a way out is followed this far beyond the box that holds the whole unit, where nothing of the unit is left to meet
WALL_MM = (
    0.5  # beyond the pin, the hole goes on while there is metal this far outside the pin's radius
)


class DowelParams(SceneParams):
    pins: FileName  # {"pins": {designation: {"diameter": .., "length": ..}}, "signatures": {designation: [..]}}
    count: int = Field(default=2, ge=1)
    min_engagement_diameters: float = Field(default=1.5, gt=0.0)
    min_apart_share: float = Field(default=0.5, gt=0.0)  # of the joint face's longer side
    accepted_mm: float = Field(default=0.02, ge=0.0)  # a length at a limit passes
    fit_mm: float = Field(
        default=0.01, gt=0.0
    )  # on the radius: the hole is the pin's diameter within twice this
    chamfer_mm: float = Field(
        default=0.5, ge=0.0
    )  # the hole's edge may be broken this far at the joint and at the pin's ends
    way_inset_mm: float = Field(
        default=0.05, gt=0.0
    )  # the way out is probed this far inside the pin's radius
    step_mm: float = Field(default=0.25, gt=0.0)  # stations along a pin and its hole
    ring: int = Field(default=12, ge=6)


def find_pins(solids: list[SolidModel], table: dict) -> dict[int, str]:
    """Index of each solid that is a catalogue pin, with its designation."""
    prints = {name: np.asarray(values) for name, values in table["signatures"].items()}
    found = {}
    for i, solid in enumerate(solids):
        mine = np.asarray(signature(solid))
        name = next(
            (
                n
                for n, want in prints.items()
                if np.all(np.abs(mine - want) <= SAME_PART * np.abs(want))
            ),
            None,
        )
        if name is not None:
            found[i] = name
    return found


def without_pins(candidate: Path, pins_file: Path, to: Path) -> int:
    """Write the model without its catalogue pins; the number of pins left out."""
    solids = SolidModel.from_step(candidate).solids()
    pins = find_pins(solids, json.loads(pins_file.read_text()))
    SolidModel.from_solids([s for i, s in enumerate(solids) if i not in pins]).to_step(to)
    return len(pins)


def _inside(point: Array, among: list[SolidModel]) -> int | None:
    x, y, z = (float(v) for v in point)
    for k, solid in enumerate(among):
        box = solid.bounding_box
        if all(
            box.min[a] - 0.1 <= (x, y, z)[a] <= box.max[a] + 0.1 for a in range(3)
        ) and solid.contains((x, y, z)):
            return k
    return None


def _ring(p: Array, u: Array, radius: float, count: int) -> Array:
    e1 = np.cross(u, (1.0, 0.0, 0.0) if abs(u[0]) < 0.9 else (0.0, 1.0, 0.0))
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    angles = (np.arange(count) + 0.5) * 2 * math.pi / count
    return p + radius * (np.cos(angles)[:, None] * e1 + np.sin(angles)[:, None] * e2)


def main_joint(case: SolidModel, cover: SolidModel) -> tuple[Array, float, float, float] | None:
    """The joint face: of all the planes in which flat faces of the two parts touch, the one
    with the most touching area. Its normal, its place along the normal, the longer side of
    the smallest box square to x, y and z that holds the touching faces, and their area."""
    planes: dict[tuple, list] = {}
    for face_a, n_a, p_a in flat_faces(case.shape):
        for face_b, n_b, p_b in flat_faces(cover.shape):
            if float(n_a @ n_b) > -1 + 1e-6 or abs(float((p_b - p_a) @ n_a)) > 0.02:
                continue
            n = n_a if tuple(np.round(n_a, 4)) > tuple(np.round(-n_a, 4)) else -n_a
            key = (*np.round(n, 4), round(float(p_a @ n), 2))
            for shared in face_a.intersect(face_b).Faces():
                box = shared.BoundingBox()
                entry = planes.setdefault(key, [0.0, [], n, float(p_a @ n)])
                entry[0] += shared.Area()
                entry[1] += [np.array(v.toTuple()) for v in shared.Vertices()]
                entry[1] += [
                    np.array([box.xmin, box.ymin, box.zmin]),
                    np.array([box.xmax, box.ymax, box.zmax]),
                ]
    if not planes:
        return None
    area, points, n, at = max(planes.values(), key=lambda e: e[0])
    on = np.array(points)
    return n, at, float((on.max(axis=0) - on.min(axis=0)).max()), float(area)


def read_pin(pin: SolidModel, data: Mapping[str, float], case: SolidModel, cover: SolidModel, others: list[SolidModel], unit_box: tuple[Array, Array],
             joint: tuple[Array, float, float, float], parsed: DowelParams) -> dict:  # fmt: skip
    """One pin against the two parts it locates (``case``, ``cover``), their joint face and
    every other solid of the unit (``others``: custom parts beyond the two, catalogue parts,
    the other pin, the shafts)."""
    pose = _pose(pin)
    assert pose is not None
    p, u, lo, hi = pose[0], pose[1], pose[2], pose[3]
    r = data["diameter"] / 2
    two = [case, cover]
    problems: list[str] = []
    n, at, _, _ = joint
    out = {
        "axis_point": [round(float(v), 3) for v in p],
        "axis": [round(float(v), 4) for v in u],
        "in_case_mm": 0.0,
        "in_cover_mm": 0.0,
        "ends": [],
        "p": p,
        "u": u,
    }
    # 1. Square to the joint face, and across it.
    if 1 - abs(float(u @ n)) > SQUARE:
        return out | {
            "problems": [
                f"the pin is not square to the joint face between case and cover (off by {math.degrees(math.acos(min(1.0, abs(float(u @ n))))):.2f} degrees)"
            ]
        }
    cross = (at - float(p @ n)) / float(u @ n)  # where along the pin its axis meets the joint face
    if not lo < cross < hi:
        return out | {"problems": ["the pin does not cross the joint face between case and cover"]}
    # 2. The hole round the pin: one of the two parts below the joint, the other above, everywhere just outside the pin.
    stations = np.append(
        np.arange(lo + parsed.fit_mm, hi - parsed.fit_mm, parsed.step_mm), hi - parsed.fit_mm
    )
    edge = parsed.chamfer_mm + parsed.accepted_mm
    sides: dict[bool, set] = {False: set(), True: set()}
    bare = hit = 0
    for t in stations:
        forgiven = (
            abs(t - cross) <= edge or t - lo <= edge or hi - t <= edge
        )  # a broken edge at the joint or at the hole's mouth
        for q in _ring(p + t * u, u, r + parsed.fit_mm, parsed.ring):
            holder = _inside(q, two)
            if holder is None:
                bare += 0 if forgiven else 1
            elif abs(t - cross) > parsed.accepted_mm:
                sides[bool(t > cross)].add(holder)
        # 3. The pin shares no space: just inside its surface and on its axis nothing else is solid.
        for q in (*_ring(p + t * u, u, r - parsed.fit_mm, parsed.ring), p + t * u):
            if _inside(q, [*two, *others]) is not None:
                hit += 1
    if bare:
        problems.append(
            f"at {bare} points just outside the pin there is no metal of case or cover: the hole is not a full hole of the pin's diameter"
        )
    if hit:
        problems.append(
            f"{hit} points of the pin lie in another part: the hole is smaller than the pin, or another part stands in it"
        )
    if not (len(sides[False]) == 1 and len(sides[True]) == 1 and sides[False] != sides[True]):
        problems.append(
            "the pin is not in the case on one side of the joint face and in the cover on the other"
        )
    below, above = cross - lo, hi - cross
    low_is_case = sides[False] == {0}
    out["in_case_mm"], out["in_cover_mm"] = (
        (round(below, 3), round(above, 3)) if low_is_case else (round(above, 3), round(below, 3))
    )
    need = parsed.min_engagement_diameters * data["diameter"]
    if min(below, above) < need - parsed.accepted_mm:
        problems.append(
            f"{out['in_case_mm']:.2f} mm of the pin in the case and {out['in_cover_mm']:.2f} mm in the cover; {need:g} mm wanted in each"
        )
    # 4. Each end of the hole: stops in the metal, or out of the unit with a clear way on.
    corner_lo, corner_hi = unit_box
    ends = [
        _end(p + start * u, way, r, two, others, corner_lo, corner_hi, parsed)
        for start, way in ((hi, u), (lo, -u))
    ]
    for end in ends:
        if end not in ("blind", "out"):
            problems.append(f"an end of the hole: {end}")
    if "out" not in ends:
        problems.append("neither end of the hole comes out of the unit: the pin cannot be put in")
    return out | {"ends": ends, "problems": problems}


def _end(
    start: Array,
    way: Array,
    r: float,
    two: list[SolidModel],
    others: list[SolidModel],
    corner_lo: Array,
    corner_hi: Array,
    parsed: DowelParams,
) -> str:
    """Follow the hole from the pin's end face outwards. While the hole has its wall it may
    end in the metal, flat or with a drill point no deeper than the pin's radius. Once the
    wall has ended the hole has come out: from there the whole width of the pin must stay
    clear until the unit is left behind."""
    in_hole, ragged, s = True, 0.0, parsed.fit_mm
    while True:
        centre = start + s * way
        if np.any(centre < corner_lo - REACH_MM) or np.any(centre > corner_hi + REACH_MM):
            return "out"
        bore = [
            centre,
            *_ring(centre, way, 0.5 * r, 8),
            *_ring(centre, way, r - parsed.way_inset_mm, parsed.ring),
        ]
        if any(_inside(q, others) is not None for q in bore):
            return "another part stands in the hole or in the way out of it"
        metal = sum(1 for q in bore if _inside(q, two) is not None)
        if metal == len(bore):
            return (
                "blind"
                if in_hole
                else "the hole breaks into a space and its line runs into metal again"
            )
        if metal:
            if not in_hole:
                return "the way out is partly closed by the case or the cover"
            ragged += parsed.step_mm
            if ragged > r + parsed.accepted_mm:
                return "the hole narrows or ends over more than a drill point's depth"
        elif in_hole and any(
            _inside(q, two) is None for q in _ring(centre, way, r + WALL_MM, parsed.ring)
        ):
            in_hole = False  # the wall of the hole has ended: from here on the way must stay clear
        s += parsed.step_mm


def analyse(
    pins: list[tuple[SolidModel, Mapping[str, float]]],
    custom: list[SolidModel],
    others: list[SolidModel],
    parsed: DowelParams,
) -> tuple[list[str], dict]:
    """Problems and readings. ``custom``: every custom part; ``others``: every other solid
    of the unit that is not a pin (catalogue parts and the shafts; not the machine)."""
    problems: list[str] = []
    measured: dict = {"pins": len(pins)}
    if len(pins) != parsed.count:
        return [f"{len(pins)} catalogue pins in the model; {parsed.count} wanted"], measured
    if len(custom) < 2:
        return ["fewer than two custom parts"], measured
    by_size = sorted(custom, key=lambda m: -m.volume)
    case, cover = by_size[0], by_size[1]
    joint = main_joint(case, cover)
    if joint is None:
        return ["case and cover do not touch in a flat face"], measured
    measured |= {
        "joint_normal": [round(float(v), 4) for v in joint[0]],
        "joint_longer_side_mm": round(joint[2], 3),
        "joint_area_mm2": round(joint[3], 1),
    }
    rest = [*by_size[2:], *others]
    unit = [*custom, *others]
    corner_lo = np.min([m.bounding_box.min for m in unit], axis=0)
    corner_hi = np.max([m.bounding_box.max for m in unit], axis=0)
    read = []
    for k, (pin, data) in enumerate(pins):
        other_pins = [q for j, (q, _) in enumerate(pins) if j != k]
        one = read_pin(
            pin, data, case, cover, [*rest, *other_pins], (corner_lo, corner_hi), joint, parsed
        )
        problems += [f"pin {k + 1}: {text}" for text in one["problems"]]
        read.append(one)
    if len(read) == 2:
        a, b = read
        rel = b["p"] - a["p"]
        apart = float(
            np.linalg.norm(rel - (rel @ joint[0]) * joint[0])
        )  # measured in the joint face
        measured["apart_mm"] = round(apart, 3)
        if apart < parsed.min_apart_share * joint[2] - parsed.accepted_mm:
            problems.append(
                f"the pins stand {apart:.2f} mm apart; {parsed.min_apart_share * joint[2]:.2f} mm wanted"
            )
    measured["each"] = [
        {k: v for k, v in one.items() if k not in ("p", "u", "problems")} for one in read
    ]
    return problems, measured


class CoverDoweled(Verifier):
    @property
    def name(self) -> str:
        return "cover_doweled"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = DowelParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        table = json.loads((hidden_dir / parsed.pins).read_text())
        solids = SolidModel.from_step(candidate_step_path).solids()
        found = find_pins(solids, table)
        expected: dict[str, JsonValue] = {
            "pins": parsed.count,
            "min_engagement_diameters": parsed.min_engagement_diameters,
            "min_apart_share": parsed.min_apart_share,
        }
        if len(found) != parsed.count:
            return CheckResult(
                name=self.name,
                passed=False,
                measured={"pins": len(found)},
                expected=expected,
                details=f"{len(found)} catalogue pins in the model; {parsed.count} wanted",
            )
        with tempfile.TemporaryDirectory() as folder:
            bare = Path(folder) / "without_pins.step"
            SolidModel.from_solids([s for i, s in enumerate(solids) if i not in found]).to_step(
                bare
            )
            try:
                scene = load_scene(
                    bare,
                    hidden_dir,
                    SceneParams(
                        fixed=parsed.fixed, catalogue=parsed.catalogue, shafts=parsed.shafts
                    ),
                )
            except CandidateError as error:
                return CheckResult(
                    name=self.name,
                    passed=False,
                    measured={"pins": len(found)},
                    expected=expected,
                    details=str(error),
                )
        custom = [scene.solids[i] for i in scene.custom]
        others = [scene.solids[i] for i in scene.everything_but(*scene.custom, *scene.machine)]
        pins = [(solids[i], table["pins"][name]) for i, name in found.items()]
        problems, measured = analyse(pins, custom, others, parsed)
        measured["designations"] = sorted(found.values())
        return CheckResult(
            name=self.name,
            passed=not problems,
            measured=measured,
            expected=expected,
            details="; ".join(problems),
        )


VERIFIERS = [CoverDoweled()]
