"""Measure a solid as a round bar on a curved centreline: a pipe, hose or cable
modelled by its outside surface.

On such a surface one principal curvature is ``1 / section radius`` everywhere, and
the other is set by how tightly the centreline bends. Both are read from the surface
itself, so the measurement does not depend on how the solid was modelled.
"""

from __future__ import annotations

import math

import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCP.gp import gp_Pnt2d
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN
from OCP.TopExp import TopExp
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
from pydantic import BaseModel, ConfigDict

from frontiercad.geometry.model import SolidModel, Vec3

SAMPLES_PER_DIRECTION = 24
STRAIGHT_CURVATURE = 1e-9  # 1/mm; below this a surface direction counts as straight


class FlatFace(BaseModel):
    """A planar face: where it is, which way it faces (out of the material), its area."""

    model_config = ConfigDict(frozen=True)

    centre: Vec3
    normal: Vec3
    area: float


class TubeMeasurement(BaseModel):
    """What the surface of a solid says about it as a round bar.

    ``section_radius_min`` and ``_max`` bound the radius of the cross-section over
    every curved face. ``min_bend_radius`` is the tightest centreline radius, ``None``
    when the bar is straight. ``max_kink_deg`` is the largest angle between the
    surface normals of two curved faces along the edge they share: zero on a smooth
    bar, large at a mitred corner. On anything that is not a round bar the numbers
    are still defined, and at least one of them is far from what a bar would give.
    """

    model_config = ConfigDict(frozen=True)

    flat_faces: tuple[FlatFace, ...]
    section_radius_min: float
    section_radius_max: float
    min_bend_radius: float | None
    max_kink_deg: float


def measure_tube(model: SolidModel) -> TubeMeasurement:
    shape = model.shape
    flat: list[FlatFace] = []
    section_min, section_max, bend = math.inf, 0.0, math.inf
    for face in shape.Faces():
        if face.geomType() == "PLANE":
            flat.append(
                FlatFace(
                    centre=face.Center().toTuple(),
                    normal=face.normalAt().toTuple(),
                    area=face.Area(),
                )
            )
            continue
        for section, other in _principal_curvatures(face):
            radius = 1.0 / abs(section)
            section_min, section_max = min(section_min, radius), max(section_max, radius)
            if abs(other) > STRAIGHT_CURVATURE:
                # Opposite signs: the inside of a bend, where the surface is nearest
                # the centre of the bend. Same sign: the outside.
                inside = section * other < 0.0
                bend = min(bend, 1.0 / abs(other) + (radius if inside else -radius))
    return TubeMeasurement(
        flat_faces=tuple(flat),
        section_radius_min=section_min if section_max > 0.0 else 0.0,
        section_radius_max=section_max,
        min_bend_radius=None if math.isinf(bend) else bend,
        max_kink_deg=_max_kink_deg(shape),
    )


def _principal_curvatures(face: cq.Face) -> list[tuple[float, float]]:
    """``(larger, smaller)`` principal curvature by magnitude, on a grid over the face."""
    adaptor = BRepAdaptor_Surface(face.wrapped)
    inside = BRepTopAdaptor_FClass2d(face.wrapped, 1e-7)
    u0, u1 = adaptor.FirstUParameter(), adaptor.LastUParameter()
    v0, v1 = adaptor.FirstVParameter(), adaptor.LastVParameter()
    n = SAMPLES_PER_DIRECTION
    found: list[tuple[float, float]] = []
    for i in range(n):
        for j in range(n):
            u = u0 + (i + 0.5) / n * (u1 - u0)
            v = v0 + (j + 0.5) / n * (v1 - v0)
            if inside.Perform(gp_Pnt2d(u, v)) != TopAbs_IN:
                continue
            props = BRepLProp_SLProps(adaptor, u, v, 2, 1e-7)
            if not props.IsCurvatureDefined():
                continue
            small, large = sorted((props.MaxCurvature(), props.MinCurvature()), key=abs)
            if abs(large) > STRAIGHT_CURVATURE:
                found.append((large, small))
    if face.geomType() == "TORUS":
        # The grid can miss the innermost circle of a torus; its radii are exact.
        torus = adaptor.Torus()
        found.append(
            (1.0 / torus.MinorRadius(), -1.0 / (torus.MajorRadius() - torus.MinorRadius()))
        )
    return found


def _max_kink_deg(shape: cq.Shape) -> float:
    edge_faces = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape.wrapped, TopAbs_EDGE, TopAbs_FACE, edge_faces)
    worst = 0.0
    for index in range(1, edge_faces.Extent() + 1):
        faces = [cq.Face(f) for f in edge_faces.FindFromIndex(index)]
        curved = [f for f in faces if f.geomType() != "PLANE"]
        if len(curved) != 2 or curved[0].wrapped.IsSame(curved[1].wrapped):
            continue
        edge = cq.Edge(edge_faces.FindKey(index))
        for fraction in (0.25, 0.5, 0.75):
            point = edge.positionAt(fraction)
            cos_angle = curved[0].normalAt(point).dot(curved[1].normalAt(point))
            worst = max(worst, math.degrees(math.acos(max(-1.0, min(1.0, cos_angle)))))
    return worst
