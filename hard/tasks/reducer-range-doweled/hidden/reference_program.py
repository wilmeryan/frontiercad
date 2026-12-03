"""Reference program for task sp7, ``reducer-range-doweled``: reads one order and writes the
reducer for it. It uses only what the agent is given: CadQuery, numpy, ``catalogue.py``
and the order's folder. It is the proof that the job can be done, not a bar: nothing is
scored against it.

    python sp7_reference.py <order>.json <out>.step

Layout, as in the single-unit tasks: a box case open at +z with the a-side seats in its
floor, a plate cover with the b-side seats, round bosses standing out round each seat,
feet reaching to the customer's holes, a drain plug through the floor at the bottom of
the sump and a filler plug through the floor above the shafts.

What changes with the installation. A wall is as thick as its side of the installation
lets it be, down to THIN. A cover screw sits a fixed way in from the outside of the box;
where the wall is thinner than the screw needs, a pad stands into the oil space round it,
so a screw can only go where the gears leave room for its pad. Where the guard plate
stands in the way of the key, the screw is put in from the other side, its head sunk in
the case and its thread in the cover. The screws are chosen so that every point of the
joint is near one.

Milled (DG-07 6.1, issue 5): everything is cut along z but the foot holes. The oil space's
outline is what a cutter of CUTTER_R leaves of the room less the pads (opened by that
radius), and the bosses outside are joined where they stand nearer than a cutter's width
(closed by it), so no inside corner is tighter than the cutter and no gap narrower.

Located (DG-07 6.2, issue 6): two parallel pins along z across the joint, half in the cover
and half in the case, each in a hole drilled from the cover's outside and blind in the
case. A pin sits like a cover screw, a fixed way in from the outside of the box with a pad
into the oil space where the wall is thin, clear of the cover's bosses (its way in) and of
the screws. Of all such places the two furthest apart are taken.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import cadquery as cq
import numpy as np

import catalogue as cat

WALL, THIN, FLOOR, COVER, BOSS_WALL = 12.0, 3.4, 10.0, 12.0, 6.0
TIP_CLEAR = 2.0  # gear tips to the walls
SEAT_TO_WALL, CORNER = 2.0, 6.0
PLAY, WEB, END_CLEAR = 0.3, 4.0, 2.0
FOOT_THICK, FOOT_REACH = 10.0, 12.0
HEAD_WAY = 8.0  # the foot screw's head and key, from the hole's axis
SCREW, SCREW_LENGTH, RUNOUT = "M3", 20, 3.0
BACK_LENGTH, BACK_CLAMPED = 16, 8.0  # a screw put in from the case side: its length, and the case under its head
PLUG = "DIN 908 M10x1"
COVERED = (37.0, 38.5, 39.4)  # from any joint point to a screw: tried in turn, the guide allows 40
KEY_MARGIN, METAL, PAD_CLEAR, APART = 0.4, 3.2, 1.5, 14.0  # round a hole; pad to gear tip; screw to screw
CUTTER_R = 3.2  # the 6 mm end mill, with a little to spare
PIN, PIN_BELOW, PIN_DEEPER = "ISO 8734 4x16", 8.0, 2.0  # the pin; how much of it is in the case; the hole beyond its end
PIN_TO_SCREW, PIN_TO_BOSS, PIN_SHARE = 9.0, 1.0, 0.5  # axis to a screw's axis; pin to a boss; apart, of the joint's longer side


def cyl(d: float, z0: float, z1: float, at: tuple[float, float]) -> cq.Workplane:
    lo, hi = min(z0, z1), max(z0, z1)
    return cq.Workplane("XY").workplane(offset=lo).center(*at).circle(d / 2).extrude(hi - lo)


def rod(d: float, start: tuple[float, float, float], way: tuple[float, float, float], length: float) -> cq.Workplane:
    return cq.Workplane("XY").newObject([cq.Solid.makeCylinder(d / 2, length, cq.Vector(*start), cq.Vector(*way))])


def block(x: tuple[float, float], y: tuple[float, float], z: tuple[float, float]) -> cq.Workplane:
    return cq.Workplane("XY").workplane(offset=z[0]).center((x[0] + x[1]) / 2, (y[0] + y[1]) / 2).rect(x[1] - x[0], y[1] - y[0]).extrude(z[1] - z[0])


def solid(shape: cq.Workplane) -> cq.Shape:
    solids = [s for s in shape.solids().vals() if isinstance(s, cq.Shape)]
    if len(solids) != 1:
        raise SystemExit(f"a part came out as {len(solids)} solids")
    return solids[0]


def offset(prism: cq.Workplane, z: tuple[float, float], by: float, kind: str) -> cq.Workplane | None:
    """The prism along z with its outline moved out (or, negative, in) by ``by``."""
    out: cq.Workplane | None = None
    for face in prism.faces("<Z").vals():
        if len(face.innerWires()):
            raise SystemExit("an outline with an island")
        wires = cq.Workplane("XY").workplane(offset=min(z)).add(face.outerWire()).toPending().offset2D(by, kind)
        if not wires.vals():
            continue
        piece = wires.extrude(abs(z[1] - z[0]))
        out = piece if out is None else out.union(piece)
    return out


def opened(prism: cq.Workplane, z: tuple[float, float]) -> cq.Workplane:
    """What a cutter of CUTTER_R standing along z can clear of the prism."""
    inner = offset(prism, z, -CUTTER_R, "intersection")
    if inner is None:
        raise SystemExit("no room for the cutter")
    out = offset(inner, z, CUTTER_R, "arc")
    assert out is not None
    return out


def closed(prism: cq.Workplane, z: tuple[float, float]) -> cq.Workplane:
    """The prism with every valley and gap the cutter cannot enter filled."""
    outer = offset(prism, z, CUTTER_R, "intersection")
    assert outer is not None
    out = offset(outer, z, -CUTTER_R, "arc")
    assert out is not None
    return out


class Design:
    def __init__(self, order: dict) -> None:
        self.order = order
        g = order["gear_set"]
        self.shafts = {"pinion": order["pinion_shaft"], "gear": order["gear_shaft"]}
        self.tip = {"pinion": g["module_mm"] * (g["pinion_teeth"] + 2) / 2, "gear": g["module_mm"] * (g["gear_teeth"] + 2) / 2}
        self.x = {name: s["axis_x_mm"] for name, s in self.shafts.items()}
        self.bearings = self.choose_bearings()
        self.seats = self.make_seats()
        inst = order["installation"]
        self.base_y = inst["base_top_y_mm"]
        self.holes = [tuple(h) for h in inst["tapped_holes_xz_mm"]]
        a = {s["shaft"]: s for s in self.seats if s["side"] == "a"}
        self.x0 = self.x["pinion"] - max(self.tip["pinion"] + TIP_CLEAR, a["pinion"]["b"].outside_mm / 2 + SEAT_TO_WALL)
        self.x1 = self.x["gear"] + max(self.tip["gear"] + TIP_CLEAR, a["gear"]["b"].outside_mm / 2 + SEAT_TO_WALL)
        self.y0, self.y1 = -(self.tip["gear"] + TIP_CLEAR), self.tip["gear"] + TIP_CLEAR
        self.floor_z = max(s["inner"] for s in self.seats if s["side"] == "a")
        self.split_z = min(s["inner"] for s in self.seats if s["side"] == "b")
        self.plate_z, self.cover_top = self.floor_z - FLOOR, self.split_z + COVER
        # The outside of the box: each wall as thick as its side allows.
        low, high = min(h[0] for h in self.holes), max(h[0] for h in self.holes)
        self.ox0 = max(self.x0 - WALL, low + HEAD_WAY)
        self.ox1 = min(self.x1 + WALL, high - HEAD_WAY)
        self.oy0 = self.base_y
        self.oy1 = min(self.y1 + WALL, inst["space_mm"]["high"][1])
        for wall, side in ((self.x0 - self.ox0, "-x"), (self.ox1 - self.x1, "+x"), (self.y0 - self.oy0, "bottom"), (self.oy1 - self.y1, "top")):
            if wall < THIN - 0.01:
                raise SystemExit(f"no room for the {side} wall")
        self.screws = self.choose_screws()
        self.pins = self.choose_pins()
        self.drain_at = self.plug_place(lambda y: abs(y - (self.y0 + cat.PLUGS[PLUG].thread_mm / 2 + 1.0)) < 0.01, "drain")
        self.filler_at = self.plug_place(lambda y: y > cat.PLUGS[PLUG].thread_mm / 2 + 1.0, "filler")

    # --- bearings ---------------------------------------------------------------

    def forces(self, name: str) -> list[tuple[tuple[float, float], float]]:
        g, duty = self.order["gear_set"], self.order["duty"]
        tangential = duty["input_torque_nm"] * 1000.0 / (g["module_mm"] * g["pinion_teeth"] / 2)
        radial = tangential * math.tan(math.radians(g["pressure_angle_deg"]))
        sign = -1.0 if name == "pinion" else 1.0  # the pinion turns anticlockwise seen from +z and lies at smaller x
        pull = self.shafts[name]["belt_pull" if name == "pinion" else "chain_pull"]
        return [((sign * radial, sign * tangential), 0.0), ((pull["force_n"][0], pull["force_n"][1]), pull["at_z_mm"])]

    def loads(self, name: str, pair: tuple[cat.Bearing, cat.Bearing]) -> tuple[float, float]:
        za = self.shafts[name]["shoulders_z_mm"][0] - pair[0].width_mm / 2
        zb = self.shafts[name]["shoulders_z_mm"][1] + pair[1].width_mm / 2
        total, at_b = [0.0, 0.0], [0.0, 0.0]
        for force, z in self.forces(name):
            for k in (0, 1):
                total[k] += force[k]
                at_b[k] += force[k] * (z - za) / (zb - za)
        return math.hypot(total[0] - at_b[0], total[1] - at_b[1]), math.hypot(*at_b)

    def choose_bearings(self) -> dict[tuple[str, str], cat.Bearing]:
        duty = self.order["duty"]
        centre = abs(self.x["gear"] - self.x["pinion"])

        def fit(name: str) -> list[cat.Bearing]:
            s = self.shafts[name]
            return [b for b in cat.BEARINGS.values() if b.bore_mm == s["journal_diameter_mm"] and b.width_mm <= s["journal_length_mm"]]

        def lasting(name: str) -> list[tuple[cat.Bearing, cat.Bearing]]:
            out = []
            for pair in itertools.product(fit(name), repeat=2):
                life = [cat.rating_life_hours(b.dynamic_kn, p, self.shafts[name]["speed_rpm"]) for b, p in zip(pair, self.loads(name, pair))]
                if min(life) >= duty["required_bearing_life_h"]:
                    out.append(pair)
            return out

        best = None
        for p, g in itertools.product(lasting("pinion"), lasting("gear")):
            if min(centre - (p[k].outside_mm + g[k].outside_mm) / 2 for k in (0, 1)) < duty["wall_between_bearing_seats_mm"]:
                continue
            size = sum(b.outside_mm for b in (*p, *g))
            if best is None or size < best[0]:
                best = (size, p, g)
        if best is None:
            raise SystemExit("no bearing combination meets life and wall")
        _, p, g = best
        return {("pinion", "a"): p[0], ("pinion", "b"): p[1], ("gear", "a"): g[0], ("gear", "b"): g[1]}

    def seal(self, name: str) -> cat.Seal:
        fits = [s for s in cat.SEALS.values() if s.shaft_mm == self.shafts[name]["extension_diameter_mm"]]
        return min(fits, key=lambda s: s.bore_mm)

    # --- seats ------------------------------------------------------------------

    def make_seats(self) -> list[dict]:
        out = []
        for (name, side), b in self.bearings.items():
            s = self.shafts[name]
            sign = -1.0 if side == "a" else 1.0
            inner = s["shoulders_z_mm"][0 if side == "a" else 1]
            bottom = inner + sign * (b.width_mm + PLAY / 2)
            journal_end = inner + sign * s["journal_length_mm"]
            exits = (s["end_z_mm"] < 0) == (side == "a")
            relief_d = round((b.bore_mm + b.outside_mm) / 2 + b.housing_shoulder_max_mm) / 2
            relief = max(0.0, (journal_end - bottom) * sign) + END_CLEAR
            beyond = relief + (self.seal(name).width_mm if exits else WEB)
            widest = max(b.outside_mm, self.seal(name).bore_mm if exits else 0.0)
            out.append({"shaft": name, "side": side, "b": b, "sign": sign, "inner": inner, "bottom": bottom, "exits": exits, "relief_d": relief_d,
                        "web": bottom + sign * relief, "outer": bottom + sign * beyond, "boss_d": widest + 2 * BOSS_WALL, "at": (self.x[name], 0.0)})  # fmt: skip
        return out

    def boss(self, s: dict) -> cq.Workplane:
        """Round the seat, standing out of the floor or the cover, cut off where the box ends."""
        z = (self.floor_z if s["side"] == "a" else self.split_z, s["outer"])
        return cyl(s["boss_d"], *z, s["at"]).intersect(self.outline((min(z), max(z))))

    def bosses(self, side: str) -> cq.Workplane:
        """The bosses of one side, joined up to the height of the lower one where the cutter
        cannot pass between them."""
        seats = [s for s in self.seats if s["side"] == side]
        inside = self.floor_z if side == "a" else self.split_z
        sign = seats[0]["sign"]
        low = min((s["outer"] for s in seats), key=lambda z: sign * z)  # the lower boss's top
        z = (min(inside, low), max(inside, low))
        both: cq.Workplane | None = None
        for s in seats:
            one = cyl(s["boss_d"], *z, s["at"])
            both = one if both is None else both.union(one)
        assert both is not None
        out = closed(both, z).intersect(self.outline(z))
        for s in seats:
            out = out.union(self.boss(s))
        return out

    def pockets(self, side: str) -> cq.Workplane:
        cut: cq.Workplane | None = None
        for s in self.seats:
            if s["side"] != side:
                continue
            inside = self.floor_z if side == "a" else self.split_z
            pocket = cyl(s["b"].outside_mm, inside, s["bottom"], s["at"]).union(cyl(s["relief_d"], s["bottom"], s["web"], s["at"]))
            if s["exits"]:
                pocket = pocket.union(cyl(self.seal(s["shaft"]).bore_mm, s["web"], s["outer"], s["at"]))
            cut = pocket if cut is None else cut.union(pocket)
        assert cut is not None
        return cut

    # --- plugs ------------------------------------------------------------------

    def plug_place(self, level, what: str) -> tuple[float, float]:
        """Where a plug goes through the floor: inside the oil space, at a height ``level``
        accepts, as far as can be from the bosses on the floor, the screws and their pads."""
        plug = cat.PLUGS[PLUG]
        hole, collar = plug.thread_mm / 2, plug.collar_mm / 2
        bosses = [s for s in self.seats if s["side"] == "a"]
        taken = [self.drain_at] if hasattr(self, "drain_at") else []

        def room(x: float, y: float) -> float:
            out = min(math.hypot(x - s["at"][0], y - s["at"][1]) - s["boss_d"] / 2 for s in bosses) - collar
            for sx, sy, back in self.screws:
                out = min(out, math.hypot(x - sx, y - sy) - self.pad_r(back) - collar)
            for sx, sy in self.pins:
                out = min(out, math.hypot(x - sx, y - sy) - self.pin_pad_r() - collar)
            for tx, ty in taken:
                out = min(out, math.hypot(x - tx, y - ty) - 2 * collar - 2.0)
            return out

        xs = [self.x0 + CORNER + 2.0 + i for i in range(int(self.x1 - self.x0 - 2 * (CORNER + 2.0)) + 1)]
        ys = [self.y0 + hole + 1.0 + 0.5 * j for j in range(int((self.y1 - self.y0 - 2 * (hole + 1.0)) / 0.5) + 1)]
        places = [(x, y) for x in xs for y in ys if level(y)]
        best = max(places, key=lambda p: room(*p), default=None)
        if best is None or room(*best) < 1.0:
            raise SystemExit(f"no room on the floor for the {what} plug")
        return best

    # --- cover screws -----------------------------------------------------------

    def pad_r(self, back: bool) -> float:
        size = cat.SCREWS[SCREW]
        return (size.counterbore_mm / 2 + 0.1 if back else size.thread_mm / 2) + METAL

    def choose_screws(self) -> list[tuple[float, float, bool]]:
        for reach in COVERED:
            chosen, left = self.screws_within(reach)
            if not left:
                return chosen
        raise SystemExit(f"{left} joint points cannot be brought near a screw")

    def screws_within(self, reach: float) -> tuple[list[tuple[float, float, bool]], int]:
        """Cover screws as (x, y, from the case side). Each sits its pad's radius in from
        the outside of the box, clear of the gears with its pad, of the bosses with its
        head and key, and of the guard plate with its key; one that the guard would shadow
        goes in from the case side. They are picked one at a time, each the one that
        brings the most of the joint within reach of a screw."""
        size = cat.SCREWS[SCREW]
        way = size.counterbore_mm / 2 + KEY_MARGIN
        guard = self.order["installation"]["guard_plate_mm"]

        def loop(inset: float) -> np.ndarray:
            ax, ay, bx, by = self.ox0 + inset, self.oy0 + inset, self.ox1 - inset, self.oy1 - inset
            corners = [(ax, ay), (bx, ay), (bx, by), (ax, by)]
            points = []
            for (px, py), (qx, qy) in zip(corners, corners[1:] + corners[:1]):
                n = max(1, int(math.hypot(qx - px, qy - py)))
                points += [(px + (qx - px) * i / n, py + (qy - py) * i / n) for i in range(n)]
            return np.array(points)

        def clear(points: np.ndarray, back: bool) -> np.ndarray:
            ok = np.ones(len(points), bool)
            for name in self.shafts:
                ok &= np.hypot(points[:, 0] - self.x[name], points[:, 1]) >= self.tip[name] + PAD_CLEAR + self.pad_r(back)
            for s in self.seats:
                if (s["side"] == "a") == back:
                    ok &= np.hypot(points[:, 0] - s["at"][0], points[:, 1] - s["at"][1]) >= s["boss_d"] / 2 + way
            if not back:
                ok &= ~((points[:, 0] > guard["x"][0] - way) & (points[:, 0] < guard["x"][1] + way) & (points[:, 1] > guard["y"][0] - way) & (points[:, 1] < guard["y"][1] + way))
            return ok

        # The joint: the box's outline less the oil space, as points 2 mm apart.
        gx = np.linspace(self.ox0, self.ox1, int((self.ox1 - self.ox0) / 2) + 2)
        gy = np.linspace(self.oy0, self.oy1, int((self.oy1 - self.oy0) / 2) + 2)
        joint = np.array([(x, y) for x in gx for y in gy if not (self.x0 + 0.5 < x < self.x1 - 0.5 and self.y0 + 0.5 < y < self.y1 - 0.5)])
        open_ = np.ones(len(joint), bool)
        chosen: list[tuple[float, float, bool]] = []
        for back in (False, True):
            points = loop(self.pad_r(back))
            points = points[clear(points, back)]
            if not len(points):
                continue
            near = np.hypot(points[:, None, 0] - joint[None, :, 0], points[:, None, 1] - joint[None, :, 1]) <= reach
            usable = np.ones(len(points), bool)
            for sx, sy, _ in chosen:
                usable &= np.hypot(points[:, 0] - sx, points[:, 1] - sy) >= APART
            while open_.any() and usable.any():
                gain = (near & open_[None, :]).sum(axis=1) * usable
                pick = int(gain.argmax())
                if gain[pick] == 0:
                    break
                chosen.append((float(points[pick, 0]), float(points[pick, 1]), back))
                open_ &= ~near[pick]
                usable &= np.hypot(points[:, 0] - points[pick, 0], points[:, 1] - points[pick, 1]) >= APART
        return chosen, int(open_.sum())

    # --- pins -------------------------------------------------------------------

    def pin_pad_r(self) -> float:
        return cat.PINS[PIN].diameter_mm / 2 + METAL

    def choose_pins(self) -> list[tuple[float, float]]:
        """Two places for the pins: on the line a pad's radius in from the outside of the
        box, the pad clear of the gears, the pin clear of the cover's bosses and of every
        screw; the two that stand furthest apart."""
        r, inset = cat.PINS[PIN].diameter_mm / 2, self.pin_pad_r()
        ax, ay, bx, by = self.ox0 + inset, self.oy0 + inset, self.ox1 - inset, self.oy1 - inset
        corners = [(ax, ay), (bx, ay), (bx, by), (ax, by)]
        places = []
        for (px, py), (qx, qy) in zip(corners, corners[1:] + corners[:1]):
            n = max(1, int(math.hypot(qx - px, qy - py)))
            places += [(px + (qx - px) * i / n, py + (qy - py) * i / n) for i in range(n)]
        points = np.array(places)
        ok = np.ones(len(points), bool)
        for name in self.shafts:
            ok &= np.hypot(points[:, 0] - self.x[name], points[:, 1]) >= self.tip[name] + PAD_CLEAR + inset
        for s in self.seats:
            if s["side"] == "b":
                ok &= np.hypot(points[:, 0] - s["at"][0], points[:, 1] - s["at"][1]) >= s["boss_d"] / 2 + r + PIN_TO_BOSS
        for sx, sy, _ in self.screws:
            ok &= np.hypot(points[:, 0] - sx, points[:, 1] - sy) >= PIN_TO_SCREW
        points = points[ok]
        if len(points) < 2:
            raise SystemExit("no two places for the pins")
        apart = np.hypot(points[:, None, 0] - points[None, :, 0], points[:, None, 1] - points[None, :, 1])
        i, j = np.unravel_index(int(apart.argmax()), apart.shape)
        if apart[i, j] < PIN_SHARE * max(self.ox1 - self.ox0, self.oy1 - self.oy0) + 1.0:
            raise SystemExit("the pins cannot stand far enough apart")
        return [(float(points[i, 0]), float(points[i, 1])), (float(points[j, 0]), float(points[j, 1]))]

    def pad(self, x: float, y: float, back: bool | None) -> cq.Workplane:
        """The metal round a screw (or, ``back`` None, a pin), from the outside of the box inwards, as deep as the case."""
        r = self.pin_pad_r() if back is None else self.pad_r(back)
        z = (self.plate_z, self.split_z)
        gaps = {"x0": x - self.ox0, "x1": self.ox1 - x, "y0": y - self.oy0, "y1": self.oy1 - y}
        side = min(gaps, key=gaps.get)
        neck = {"x0": block((self.ox0, x), (y - r, y + r), z), "x1": block((x, self.ox1), (y - r, y + r), z),
                "y0": block((x - r, x + r), (self.oy0, y), z), "y1": block((x - r, x + r), (y, self.oy1), z)}[side]  # fmt: skip
        return cyl(2 * r, z[0], z[1], (x, y)).union(neck)

    # --- parts ------------------------------------------------------------------

    def outline(self, z: tuple[float, float]) -> cq.Workplane:
        return block((self.ox0, self.ox1), (self.oy0, self.oy1), z)

    def case(self) -> cq.Workplane:
        body = self.outline((self.plate_z, self.split_z))
        room = cq.Workplane("XY").workplane(offset=self.floor_z).center((self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2)
        air = room.rect(self.x1 - self.x0, self.y1 - self.y0).extrude(self.split_z - self.floor_z).edges("|Z").fillet(CORNER)
        for x, y, back in self.screws:
            air = air.cut(self.pad(x, y, back))
        for x, y in self.pins:
            air = air.cut(self.pad(x, y, None))
        body = body.cut(opened(air, (self.floor_z, self.split_z)))
        body = body.union(self.bosses("a"))
        low, high = min(h[0] for h in self.holes), max(h[0] for h in self.holes)
        foot_y = (self.base_y, self.base_y + FOOT_THICK)
        body = body.union(block((low - FOOT_REACH, self.ox0), foot_y, (self.plate_z, self.split_z)))
        body = body.union(block((self.ox1, high + FOOT_REACH), foot_y, (self.plate_z, self.split_z)))
        body = body.cut(self.pockets("a"))
        size = cat.SCREWS[SCREW]
        for x, y, back in self.screws:
            if back:
                seat = self.split_z - BACK_CLAMPED
                body = body.cut(cyl(size.counterbore_mm + 0.2, self.plate_z, seat, (x, y)))
                body = body.cut(cyl(size.clearance_hole_mm, seat, self.split_z, (x, y)))
            else:
                body = body.cut(cyl(size.thread_mm, self.split_z, self.split_z - (SCREW_LENGTH - COVER + RUNOUT), (x, y)))
        for hx, hz in self.holes:
            if not self.plate_z + 8.0 <= hz <= self.split_z - 8.0:
                raise SystemExit("a tapped hole of the base lies outside the case's depth")
            body = body.cut(rod(cat.SCREWS[self.order["installation"]["foot_screw"]].clearance_hole_mm, (hx, self.base_y, hz), (0.0, 1.0, 0.0), FOOT_THICK))
        for place in (self.drain_at, self.filler_at):
            body = body.cut(cyl(cat.PLUGS[PLUG].thread_mm, self.plate_z, self.floor_z, place))
        for place in self.pins:
            body = body.cut(cyl(cat.PINS[PIN].diameter_mm, self.split_z, self.split_z - PIN_BELOW - PIN_DEEPER, place))
        return body

    def cover(self) -> cq.Workplane:
        body = self.outline((self.split_z, self.cover_top))
        body = body.union(self.bosses("b"))
        body = body.cut(self.pockets("b"))
        size = cat.SCREWS[SCREW]
        for x, y, back in self.screws:
            body = body.cut(cyl(size.thread_mm if back else size.clearance_hole_mm, self.split_z, self.cover_top, (x, y)))
        for place in self.pins:
            body = body.cut(cyl(cat.PINS[PIN].diameter_mm, self.split_z, self.cover_top, place))
        return body

    def parts(self) -> list[cq.Shape]:
        out = [solid(self.case()), solid(self.cover())]
        for s in self.seats:
            b = s["b"]
            out.append(solid(cat.bearing(b.designation).translate((*s["at"], min(s["inner"], s["inner"] + s["sign"] * b.width_mm)))))
            if s["exits"]:
                seal = self.seal(s["shaft"])
                out.append(solid(cat.seal(seal.designation).translate((*s["at"], min(s["outer"], s["outer"] - s["sign"] * seal.width_mm)))))
        for x, y, back in self.screws:
            if back:
                screw = cat.screw(f"ISO 4762 {SCREW}x{BACK_LENGTH}").rotate((0, 0, 0), (1, 0, 0), 180).translate((x, y, self.split_z - BACK_CLAMPED))
            else:
                screw = cat.screw(f"ISO 4762 {SCREW}x{SCREW_LENGTH}").translate((x, y, self.cover_top))
            out.append(solid(screw))
        for place in (self.drain_at, self.filler_at):
            out.append(solid(cat.plug(PLUG).rotate((0, 0, 0), (1, 0, 0), 180).translate((*place, self.plate_z))))
        for place in self.pins:
            out.append(solid(cat.pin(PIN).translate((*place, self.split_z - PIN_BELOW))))
        return out


def main(order_file: Path, target: Path) -> None:
    order = json.loads(order_file.read_text())
    shapes = Design(order).parts()  # ours and the catalogue's; the shafts and the machine part are added by the buyer
    cq.exporters.export(cq.Workplane("XY").newObject([cq.Compound.makeCompound(shapes)]), str(target))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
