"""``milled_from_plate``: each custom part of a gear unit can be cut from one piece of
plate on a three-axis machining centre with flat-ended cutters down to a stated diameter.

Two measures on each custom part, both against what a cutter standing along +-x, +-y or
+-z leaves:

reach    air inside the part's own box that the smallest cutter cannot remove from any of
         the six sides (cells; ``milling.reached_from``). Round holes with a straight way
         in along their axis are drilled or bored and are left out; so is what is thinner
         than ``sliver_mm`` and within that distance of cleared air (cell noise along walls,
         and the corner residue that the second measure counts exactly; a slit is not). What is left is a hollow behind other metal or a slot
         narrower than the cutter.
corners  the length of inside corners that a flat-ended cutter cannot make sharp (exact,
         on the faces and edges of the solid). An inside edge is makeable sharp only when
         one of its faces is a flat floor square to a machine axis that is seen straight
         from its own side, with the other face standing on it. Two walls meeting, a round
         boss meeting a wall, a wall meeting a bore: these need the cutter's radius. A
         hollow rounding of less than the cutter's radius counts as well.

A hidden check: the brief states the fact, not this measure.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.GCPnts import GCPnts_AbscissaPoint
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Cylinder, GeomAbs_Plane
from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCP.GeomLProp import GeomLProp_SLProps
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_REVERSED
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
from pydantic import Field, JsonValue
from scipy import ndimage

import frontiercad_hard.loads as _loads
from frontiercad.geometry.model import SolidModel
from frontiercad.verifiers.base import CheckResult, Verifier
from frontiercad_hard.gearbox import SceneParams, load_scene
from frontiercad_hard.milling import AXIS_DIRECTIONS, reached_from

Array = np.ndarray

# Normals within 20 degrees are one surface going on: a curve drawn in straight pieces. A 3 mm
# cutter leaves 3 (1 / cos(turn / 2) - 1) at such a joint, under 0.05 mm up to 20 degrees.
SMOOTH = math.cos(math.radians(20.05))
SQUARE = 0.2  # a wall stands on a floor within about 11 degrees of square
ON_AXIS = 0.999  # a floor is square to a machine axis
WHOLE = 2 * math.pi - 0.05
MAX_CELLS = 150_000_000


class MilledParams(SceneParams):
    tool_diameter_mm: float = Field(default=6.0, gt=0.0)
    cell_mm: float = Field(default=0.5, gt=0.0)
    sliver_mm: float = Field(default=2.0, gt=0.0)
    max_unreached_mm3: float = Field(default=100.0, ge=0.0)  # each part
    max_sharp_inside_mm: float = Field(default=10.0, ge=0.0)  # each part
    min_edge_mm: float = Field(default=1.0, ge=0.0)
    probe_mm: float = Field(default=0.05, gt=0.0)


# --- the solid's faces ----------------------------------------------------------------------


def _vec(p: object) -> Array:
    return np.array([p.X(), p.Y(), p.Z()])  # type: ignore[attr-defined]


def _normal_at(face: object, p: Array) -> Array | None:
    """Outward normal of the face at the point of it nearest to ``p``."""
    surface = BRep_Tool.Surface_s(face)
    projection = GeomAPI_ProjectPointOnSurf(gp_Pnt(*map(float, p)), surface)
    if projection.NbPoints() == 0:
        return None
    u, v = projection.LowerDistanceParameters()
    props = GeomLProp_SLProps(surface, u, v, 1, 1e-6)
    if not props.IsNormalDefined():
        return None
    n = _vec(props.Normal())
    return -n if face.Orientation() == TopAbs_REVERSED else n  # type: ignore[attr-defined]


class _Solid:
    def __init__(self, model: SolidModel) -> None:
        self.shape = model.shape.wrapped
        self.faces = list(model.shape.Faces())
        self._classifier = BRepClass3d_SolidClassifier(self.shape)
        self._shooter = IntCurvesFace_ShapeIntersector()
        self._shooter.Load(self.shape, 1e-6)

    def inside(self, p: Array) -> bool:
        self._classifier.Perform(gp_Pnt(*map(float, p)), 1e-7)
        return self._classifier.State() == TopAbs_IN

    def blocked(self, p: Array, d: Array) -> bool:
        """Does the half line from ``p`` along ``d`` meet the part."""
        self._shooter.Perform(gp_Lin(gp_Pnt(*map(float, p)), gp_Dir(*map(float, d))), 1e-3, 1e5)
        return self._shooter.NbPnt() > 0


def _hollow_cylinders(solid: _Solid) -> list[dict]:
    """Every cylindrical face whose material lies outside it: axis, radius, extent along
    the axis and how far round it goes."""
    out = []
    for face in solid.faces:
        s = BRepAdaptor_Surface(face.wrapped)
        if s.GetType() != GeomAbs_Cylinder:
            continue
        axis = s.Cylinder().Axis()
        o, u = _vec(axis.Location()), _vec(axis.Direction())
        u0, u1, v0, v1 = (
            s.FirstUParameter(),
            s.LastUParameter(),
            s.FirstVParameter(),
            s.LastVParameter(),
        )
        mid = _vec(s.Value((u0 + u1) / 2, (v0 + v1) / 2))
        radial = mid - o - ((mid - o) @ u) * u
        n = _normal_at(face.wrapped, mid)
        if n is None or n @ radial >= 0:  # a boss or a shaft, not a hollow
            continue
        ends = [(_vec(s.Value(a, b)) - o) @ u for a in (u0, u1) for b in (v0, v1)]
        out.append(
            {
                "o": o,
                "u": u,
                "r": float(s.Cylinder().Radius()),
                "lo": min(ends),
                "hi": max(ends),
                "span": abs(u1 - u0),
                "face": face.wrapped,
            }
        )
    return out


def _round_holes(solid: _Solid, hollows: list[dict]) -> list[dict]:
    """Whole round holes with a straight way in along their axis from at least one end:
    drilled, reamed, bored or tapped. Faces of one hole (halves, steps of equal radius)
    are taken together."""
    groups: list[list[dict]] = []
    for h in hollows:
        for g in groups:
            k = g[0]
            off = h["o"] - k["o"]
            if (
                abs(h["r"] - k["r"]) < 1e-3
                and 1 - abs(float(h["u"] @ k["u"])) < 1e-6
                and np.linalg.norm(off - (off @ k["u"]) * k["u"]) < 1e-3
            ):
                g.append(h)
                break
        else:
            groups.append([h])
    holes = []
    for g in groups:
        k = g[0]
        # pieces of one hole lie along the axis: at any height the faces there must go all the way round
        marks = sorted(
            {
                round(float((h["o"] - k["o"]) @ k["u"] + t * (1 if h["u"] @ k["u"] > 0 else -1)), 4)
                for h in g
                for t in (h["lo"], h["hi"])
            }
        )
        spans = []
        for a, b in zip(marks, marks[1:], strict=False):  # noqa: RUF007
            if b - a < 1e-3:
                continue
            m = (a + b) / 2
            total = 0.0
            for h in g:
                s = 1 if h["u"] @ k["u"] > 0 else -1
                base = float((h["o"] - k["o"]) @ k["u"])
                lo, hi = sorted((base + s * h["lo"], base + s * h["hi"]))
                if lo - 1e-6 <= m <= hi + 1e-6:
                    total += h["span"]
            if total >= WHOLE:
                spans.append((a, b))
        for a, b in spans:
            e1 = np.cross(k["u"], [1.0, 0.0, 0.0] if abs(k["u"][0]) < 0.9 else [0.0, 1.0, 0.0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(k["u"], e1)
            offsets = [np.zeros(3)] + [
                0.9 * k["r"] * (math.cos(t) * e1 + math.sin(t) * e2) for t in (0.3, 1.9, 3.5, 5.1)
            ]
            mid = k["o"] + (a + b) / 2 * k["u"]
            way_in = any(
                not any(solid.blocked(mid + off, sign * k["u"]) for off in offsets)
                for sign in (1.0, -1.0)
            )
            if way_in:
                holes.append(
                    {
                        "o": k["o"],
                        "u": k["u"],
                        "r": k["r"],
                        "lo": a,
                        "hi": b,
                        "faces": [h["face"] for h in g],
                    }
                )
    return holes


# --- reach ----------------------------------------------------------------------------------


def unreached(
    model: SolidModel, solid: _Solid, holes: list[dict], tool: float, size: float, sliver: float
) -> tuple[float, list[dict]]:
    """Volume of air in the part's box that the cutter reaches from no side, in lumps, with
    round holes and slivers left out; and the largest lumps (volume, middle, extent)."""
    margin = math.ceil(tool / size) + 1
    box = model.bounding_box
    origin = tuple(box.min[i] - margin * size for i in range(3))
    cells = tuple(math.ceil((box.max[i] - origin[i]) / size) + margin for i in range(3))
    if math.prod(cells) > MAX_CELLS:
        raise ValueError("the part is too large for the cutter grid")
    limit = _loads.MAX_SAMPLES
    _loads.MAX_SAMPLES = MAX_CELLS
    try:
        part = _loads.material_cells(model, origin, cells, size)  # type: ignore[arg-type]
    finally:
        _loads.MAX_SAMPLES = limit
    stock = np.zeros_like(part)
    stock[tuple(slice(margin, -margin) for _ in range(3))] = True
    air = stock & ~part
    radius = tool / 2 / size
    reached = np.zeros_like(part)
    for d in AXIS_DIRECTIONS:
        reached |= reached_from(part, d, radius)
    left = air & ~reached
    cleared = air & reached
    del reached
    if not left.any():
        return 0.0, []
    # drilled: cells inside a round hole that has a way in
    index = np.argwhere(left)
    centres = (index + 0.5) * size + np.asarray(origin)
    drilled = np.zeros(len(index), bool)
    for hole in holes:
        rel = centres - hole["o"]
        t = rel @ hole["u"]
        off = np.linalg.norm(rel - t[:, None] * hole["u"], axis=1)
        # the drill's point goes on beyond the hole's end by up to its radius
        drilled |= (
            (off <= hole["r"] + 0.75 * size)
            & (t >= hole["lo"] - hole["r"] - size)
            & (t <= hole["hi"] + hole["r"] + size)
        )
    left[tuple(index[drilled].T)] = False
    cleared[tuple(index[drilled].T)] = True
    n = max(2, round(sliver / size))
    thick = ndimage.binary_opening(left, structure=np.ones((n, n, n), dtype=bool))
    # what is thinner is forgiven only within ``sliver`` of air that is cleared (the residue a
    # round cutter leaves in a corner, cell noise along a wall), not deep in a slit
    thin = left & ~thick
    if thin.any():
        where = tuple(
            slice(max(0, int(lo) - n - 1), int(hi) + n + 2)
            for lo, hi in zip(np.argwhere(thin).min(0), np.argwhere(thin).max(0), strict=True)
        )
        near = ndimage.binary_dilation(
            cleared[where], structure=ndimage.generate_binary_structure(3, 3), iterations=n
        )
        thick[where] |= thin[where] & ~near
    del cleared, thin
    labels, _count = ndimage.label(thick)
    lumps = []
    for i, where in enumerate(ndimage.find_objects(labels), 1):
        volume = float((labels[where] == i).sum()) * size**3
        middle = [
            round(origin[a] + (where[a].start + where[a].stop) / 2 * size, 1) for a in range(3)
        ]
        lumps.append(
            {
                "mm3": round(volume, 1),
                "at": middle,
                "size": [round((where[a].stop - where[a].start) * size, 1) for a in range(3)],
            }
        )
    lumps.sort(key=lambda lump: -lump["mm3"])
    return float(sum(lump["mm3"] for lump in lumps)), lumps[:4]


# --- inside corners -------------------------------------------------------------------------


def _of_a_hole(curve: BRepAdaptor_Curve, faces: list, holes: list[dict]) -> bool:
    """A circle about the axis of a round hole it borders: the bottom or a step of a
    drilled or bored hole, made by the drill or the boring tool, not by the end mill."""
    if curve.GetType() != GeomAbs_Circle:
        return False
    axis = curve.Circle().Axis()
    c, u = _vec(axis.Location()), _vec(axis.Direction())
    for hole in holes:
        if not any(f.IsSame(face) for f in hole["faces"] for face in faces):
            continue
        off = c - hole["o"]
        if (
            1 - abs(float(u @ hole["u"])) < 1e-6
            and np.linalg.norm(off - (off @ hole["u"]) * hole["u"]) < 1e-3
        ):
            return True
    return False


def sharp_inside(
    solid: _Solid, hollows: list[dict], holes: list[dict], tool: float, min_edge: float, eps: float
) -> tuple[float, float, list[dict]]:
    """Length of inside edges a flat-ended cutter cannot make sharp, the length of hollow
    roundings tighter than the cutter, and the longest of both."""
    edges = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(solid.shape, TopAbs_EDGE, TopAbs_FACE, edges)
    sharp, found = 0.0, []
    for i in range(1, edges.Extent() + 1):
        edge = TopoDS.Edge_s(edges.FindKey(i))
        faces = [TopoDS.Face_s(f) for f in edges.FindFromIndex(i)]
        if len(faces) != 2 or faces[0].IsSame(faces[1]):
            continue
        curve = BRepAdaptor_Curve(edge)
        length = GCPnts_AbscissaPoint.Length_s(curve)
        if length < min_edge:
            continue
        if _of_a_hole(curve, faces, holes):
            continue
        a, b = curve.FirstParameter(), curve.LastParameter()
        bad = 0
        for s in (0.1, 0.3, 0.5, 0.7, 0.9):
            p = _vec(curve.Value(a + s * (b - a)))
            n1, n2 = _normal_at(faces[0], p), _normal_at(faces[1], p)
            if n1 is None or n2 is None or n1 @ n2 > SMOOTH:
                continue  # the surface goes on smoothly
            if not (solid.inside(p + eps * (n1 - n2)) and solid.inside(p + eps * (n2 - n1))):
                continue  # an outside corner
            air = p + eps * (n1 + n2) / np.linalg.norm(n1 + n2)
            cut = False
            for face, n, other in ((faces[0], n1, n2), (faces[1], n2, n1)):
                floor = (
                    BRepAdaptor_Surface(face).GetType() == GeomAbs_Plane
                    and float(np.abs(n).max()) > ON_AXIS
                )
                if floor and abs(n @ other) < SQUARE and not solid.blocked(air, n):
                    cut = True  # a floor seen square on from its own side; the other face stands on it
            bad += not cut
        if bad >= 3:  # most of the edge
            sharp += length
            found.append(
                {
                    "mm": round(length, 1),
                    "at": [round(float(v), 1) for v in _vec(curve.Value((a + b) / 2))],
                    "kind": "corner",
                }
            )
    tight = 0.0
    for h in hollows:
        if (
            h["r"] < tool / 2 - 0.05
            and h["span"] < 0.75 * math.pi
            and h["hi"] - h["lo"] >= min_edge
        ):
            tight += h["hi"] - h["lo"]
            mid = h["o"] + (h["lo"] + h["hi"]) / 2 * h["u"]
            found.append(
                {
                    "mm": round(h["hi"] - h["lo"], 1),
                    "at": [round(float(v), 1) for v in mid],
                    "kind": f"radius {h['r']:.2f}",
                }
            )
    found.sort(key=lambda f: -f["mm"])
    return sharp, tight, found[:6]


def analyse(model: SolidModel, params: MilledParams) -> dict:
    solid = _Solid(model)
    hollows = _hollow_cylinders(solid)
    holes = _round_holes(solid, hollows)
    volume, lumps = unreached(
        model, solid, holes, params.tool_diameter_mm, params.cell_mm, params.sliver_mm
    )
    sharp, tight, where = sharp_inside(
        solid, hollows, holes, params.tool_diameter_mm, params.min_edge_mm, params.probe_mm
    )
    return {
        "unreached_mm3": round(volume, 1),
        "lumps": lumps,
        "sharp_inside_mm": round(sharp, 1),
        "tight_radius_mm": round(tight, 1),
        "corners": where,
    }


class MilledFromPlate(Verifier):
    """Passes when every custom part leaves at most ``max_unreached_mm3`` of air that the
    cutter cannot reach and at most ``max_sharp_inside_mm`` of inside corner that it
    cannot make."""

    @property
    def name(self) -> str:
        return "milled_from_plate"

    def run(
        self, candidate_step_path: Path, hidden_dir: Path, params: Mapping[str, JsonValue]
    ) -> CheckResult:
        parsed = MilledParams.model_validate(params)
        self.load_candidate(candidate_step_path)
        scene = load_scene(candidate_step_path, hidden_dir, parsed)
        parts, problems = [], []
        for k, i in enumerate(scene.custom):
            found = analyse(scene.solids[i], parsed)
            parts.append(found)
            if found["unreached_mm3"] > parsed.max_unreached_mm3:
                problems.append(
                    f"custom part {k}: {found['unreached_mm3']:.0f} mm3 no cutter reaches"
                )
            if found["sharp_inside_mm"] + found["tight_radius_mm"] > parsed.max_sharp_inside_mm:
                problems.append(
                    f"custom part {k}: {found['sharp_inside_mm'] + found['tight_radius_mm']:.0f} mm of inside corner the cutter cannot make"
                )
        return CheckResult(
            name=self.name,
            passed=not problems,
            measured={"parts": parts},  # type: ignore[dict-item]
            expected={
                "max_unreached_mm3": parsed.max_unreached_mm3,
                "max_sharp_inside_mm": parsed.max_sharp_inside_mm,
            },
            details="; ".join(problems),
        )


VERIFIERS = [MilledFromPlate()]
