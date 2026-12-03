"""A measured view of a B-rep shape, built on CadQuery / OpenCASCADE.

All lengths are millimetres, areas mm^2 and volumes mm^3.
"""

from __future__ import annotations

import math
from pathlib import Path

import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp_Face
from OCP.gp import gp_Pnt, gp_Vec
from OCP.TopAbs import TopAbs_IN
from pydantic import BaseModel, ConfigDict

Vec3 = tuple[float, float, float]

# Surface types reported by face-count measurements, in a fixed order.
SURFACE_TYPES: tuple[str, ...] = (
    "plane",
    "cylinder",
    "cone",
    "sphere",
    "torus",
    "bspline",
    "other",
)

_GEOM_TYPE_NAMES: dict[str, str] = {
    "PLANE": "plane",
    "CYLINDER": "cylinder",
    "CONE": "cone",
    "SPHERE": "sphere",
    "TORUS": "torus",
    "BSPLINE": "bspline",
    "BEZIER": "bspline",
}


class GeometryError(Exception):
    """A geometry operation failed."""


class StepLoadError(GeometryError):
    """A STEP file could not be read into a shape."""


class BoundingBox(BaseModel):
    """An axis-aligned box given by its two extreme corners."""

    model_config = ConfigDict(frozen=True)

    min: Vec3
    max: Vec3

    @property
    def size(self) -> Vec3:
        return (
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        )

    def within(self, outer: BoundingBox, tolerance: float) -> bool:
        """True if this box lies inside ``outer``, allowing ``tolerance`` of overshoot."""
        return all(
            self.min[i] >= outer.min[i] - tolerance and self.max[i] <= outer.max[i] + tolerance
            for i in range(3)
        )


class CylinderFace(BaseModel):
    """A cylindrical face: its axis, radius, axial extent, and whether it bounds a hole."""

    model_config = ConfigDict(frozen=True)

    origin: Vec3
    direction: Vec3
    radius: float
    start: Vec3
    end: Vec3
    is_hole: bool

    def axis_deviation(self, point: Vec3, direction: Vec3) -> tuple[float, float]:
        """Deviation of this face's axis from the line through ``point`` along ``direction``.

        Returns ``(angle_deg, offset_mm)``: the unsigned angle between the two axes, and
        the distance from this face's axial midpoint to the reference line.
        """
        ref = _normalised(direction)
        own = _normalised(self.direction)
        cos_angle = min(1.0, abs(_dot(ref, own)))
        angle = math.degrees(math.acos(cos_angle))
        mid = (
            0.5 * (self.start[0] + self.end[0]),
            0.5 * (self.start[1] + self.end[1]),
            0.5 * (self.start[2] + self.end[2]),
        )
        rel = (mid[0] - point[0], mid[1] - point[1], mid[2] - point[2])
        along = _dot(rel, ref)
        perp = (rel[0] - along * ref[0], rel[1] - along * ref[1], rel[2] - along * ref[2])
        return angle, math.sqrt(_dot(perp, perp))


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _normalised(v: Vec3) -> Vec3:
    length = math.sqrt(_dot(v, v))
    if length == 0.0:
        raise GeometryError("direction vector has zero length")
    return (v[0] / length, v[1] / length, v[2] / length)


class SolidModel:
    """A B-rep shape (one or more solids) with the measurements the benchmark needs."""

    def __init__(self, shape: cq.Shape) -> None:
        self._shape = shape

    # ----------------------------------------------------------------- construction

    @classmethod
    def from_step(cls, path: Path) -> SolidModel:
        """Read a STEP file. Raises :class:`StepLoadError` if it cannot be read."""
        if not path.is_file():
            raise StepLoadError(f"STEP file not found: {path.name}")
        try:
            shapes = [
                v for v in cq.importers.importStep(str(path)).vals() if isinstance(v, cq.Shape)
            ]
        except Exception as exc:
            raise StepLoadError(f"could not read STEP file {path.name}: {exc}") from exc
        return cls._from_shapes(shapes, StepLoadError(f"STEP file {path.name} has no shapes"))

    @classmethod
    def from_brep(cls, path: Path) -> SolidModel:
        """Read a shape previously written with :meth:`to_brep`."""
        try:
            return cls(cq.Shape.importBrep(str(path)))
        except Exception as exc:
            raise GeometryError(f"could not read BREP file {path.name}: {exc}") from exc

    @classmethod
    def from_cadquery(cls, obj: object) -> SolidModel:
        """Build from a CadQuery ``Workplane`` or ``Shape``."""
        if isinstance(obj, cq.Workplane):
            shapes = [v for v in obj.vals() if isinstance(v, cq.Shape)]
        elif isinstance(obj, cq.Shape):
            shapes = [obj]
        else:
            raise GeometryError(f"expected a cadquery Workplane or Shape, got {type(obj).__name__}")
        return cls._from_shapes(shapes, GeometryError("the CadQuery object holds no shapes"))

    @classmethod
    def from_solids(cls, models: list[SolidModel]) -> SolidModel:
        """One model holding the shapes of several."""
        return cls._from_shapes([m.shape for m in models], GeometryError("no solids given"))

    @classmethod
    def cylinder(cls, start: Vec3, direction: Vec3, radius: float, length: float) -> SolidModel:
        """A solid cylinder from ``start`` along ``direction``."""
        return cls(cq.Solid.makeCylinder(radius, length, cq.Vector(*start), cq.Vector(*direction)))

    @classmethod
    def _from_shapes(cls, shapes: list[cq.Shape], empty: GeometryError) -> SolidModel:
        if not shapes:
            raise empty
        if len(shapes) == 1:
            return cls(shapes[0])
        return cls(cq.Compound.makeCompound(shapes))

    # ------------------------------------------------------------------ persistence

    def to_step(self, path: Path) -> None:
        self._shape.exportStep(str(path))

    def to_brep(self, path: Path) -> None:
        self._shape.exportBrep(str(path))

    # ----------------------------------------------------------------- measurements

    @property
    def shape(self) -> cq.Shape:
        return self._shape

    @property
    def solid_count(self) -> int:
        return len(self._shape.Solids())

    @property
    def is_valid(self) -> bool:
        return self._shape.isValid()

    @property
    def volume(self) -> float:
        return sum(s.Volume() for s in self._shape.Solids())

    @property
    def surface_area(self) -> float:
        return self._shape.Area()

    @property
    def bounding_box(self) -> BoundingBox:
        bb = self._shape.BoundingBox()
        return BoundingBox(min=(bb.xmin, bb.ymin, bb.zmin), max=(bb.xmax, bb.ymax, bb.zmax))

    @property
    def centre_of_mass(self) -> Vec3:
        c = self._shape.Center()
        return (c.x, c.y, c.z)

    def face_type_counts(self) -> dict[str, int]:
        """Number of faces per surface type; every key of ``SURFACE_TYPES`` is present."""
        counts = dict.fromkeys(SURFACE_TYPES, 0)
        for face in self._shape.Faces():
            counts[_GEOM_TYPE_NAMES.get(face.geomType(), "other")] += 1
        return counts

    def cylinder_faces(self) -> list[CylinderFace]:
        """Every cylindrical face of the shape."""
        found: list[CylinderFace] = []
        for face in self._shape.Faces():
            if face.geomType() != "CYLINDER":
                continue
            adaptor = BRepAdaptor_Surface(face.wrapped)
            cylinder = adaptor.Cylinder()
            axis = cylinder.Axis()
            loc = axis.Location()
            direction = axis.Direction()
            origin: Vec3 = (loc.X(), loc.Y(), loc.Z())
            unit: Vec3 = (direction.X(), direction.Y(), direction.Z())
            v_first, v_last = adaptor.FirstVParameter(), adaptor.LastVParameter()
            u_mid = 0.5 * (adaptor.FirstUParameter() + adaptor.LastUParameter())
            surface_point = gp_Pnt()
            outward = gp_Vec()
            BRepGProp_Face(face.wrapped).Normal(
                u_mid, 0.5 * (v_first + v_last), surface_point, outward
            )
            rel: Vec3 = (
                surface_point.X() - origin[0],
                surface_point.Y() - origin[1],
                surface_point.Z() - origin[2],
            )
            along = _dot(rel, unit)
            radial: Vec3 = (
                rel[0] - along * unit[0],
                rel[1] - along * unit[1],
                rel[2] - along * unit[2],
            )
            normal: Vec3 = (outward.X(), outward.Y(), outward.Z())
            found.append(
                CylinderFace(
                    origin=origin,
                    direction=unit,
                    radius=cylinder.Radius(),
                    start=_along(origin, unit, v_first),
                    end=_along(origin, unit, v_last),
                    # The outward normal of the material points at the axis inside a hole.
                    is_hole=_dot(normal, radial) < 0.0,
                )
            )
        return found

    def contains(self, point: Vec3, tolerance: float = 1e-6) -> bool:
        """True if ``point`` is strictly inside the material of any solid."""
        probe = gp_Pnt(point[0], point[1], point[2])
        for solid in self._shape.Solids():
            classifier = BRepClass3d_SolidClassifier(solid.wrapped, probe, tolerance)
            if classifier.State() == TopAbs_IN:
                return True
        return False

    def solids(self) -> list[SolidModel]:
        """Each solid of the shape as a model of its own, in file order."""
        return [SolidModel(solid) for solid in self._shape.Solids()]

    def boxes_overlap(self, other: SolidModel, margin: float = 1e-6) -> bool:
        """True if the two bounding boxes overlap or touch: a cheap test before a boolean."""
        mine, theirs = self.bounding_box, other.bounding_box
        return all(
            mine.min[i] <= theirs.max[i] + margin and theirs.min[i] <= mine.max[i] + margin
            for i in range(3)
        )

    def distance_to_axis(self, point: Vec3, direction: Vec3) -> float:
        """Distance from the centre of mass to the line through ``point`` along ``direction``."""
        unit = _normalised(direction)
        centre = self.centre_of_mass
        rel: Vec3 = (centre[0] - point[0], centre[1] - point[1], centre[2] - point[2])
        along = _dot(rel, unit)
        return float(sum((rel[i] - along * unit[i]) ** 2 for i in range(3)) ** 0.5)

    def rotated(self, point: Vec3, direction: Vec3, angle_deg: float) -> SolidModel:
        """A copy turned by ``angle_deg`` about the axis through ``point`` along
        ``direction`` (right-hand rule)."""
        end = (point[0] + direction[0], point[1] + direction[1], point[2] + direction[2])
        return SolidModel(self._shape.rotate(cq.Vector(*point), cq.Vector(*end), angle_deg))

    def common_volume(self, other: SolidModel) -> float:
        """Volume shared with ``other`` (zero when the two only touch).

        Computed one pair of solids at a time. A single boolean between two shapes
        that each hold several touching solids can return a wrong volume.
        """
        total = 0.0
        for mine in self._shape.Solids():
            for theirs in other.shape.Solids():
                if not SolidModel(mine).boxes_overlap(SolidModel(theirs)):
                    continue
                try:
                    common = mine.intersect(theirs)
                except Exception as exc:
                    raise GeometryError(f"boolean intersection failed: {exc}") from exc
                total += sum(s.Volume() for s in common.Solids())
        return total

    def distance(self, other: SolidModel) -> float:
        """Smallest distance between the two shapes (zero when they touch or overlap)."""
        measured = BRepExtrema_DistShapeShape(self._shape.wrapped, other.shape.wrapped)
        if not measured.IsDone():
            raise GeometryError("distance computation failed")
        return measured.Value()

    def triangles(
        self, tolerance: float = 0.1, angular_tolerance: float = 0.2
    ) -> tuple[list[Vec3], list[tuple[int, int, int]]]:
        """A triangle mesh of the surface: ``(vertices, faces)``."""
        vertices, faces = self._shape.tessellate(tolerance, angular_tolerance)
        return [(v.x, v.y, v.z) for v in vertices], faces


def _along(origin: Vec3, unit: Vec3, distance: float) -> Vec3:
    return (
        origin[0] + distance * unit[0],
        origin[1] + distance * unit[1],
        origin[2] + distance * unit[2],
    )
