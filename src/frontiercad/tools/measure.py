"""measure: basic measurements of a solid."""

from __future__ import annotations

from pydantic import Field

from frontiercad.tools.base import Tool, ToolInput, ToolOutput

Triple = tuple[float, float, float]


class MeasureInput(ToolInput):
    handle: str = Field(description="Handle returned by run_code.")


class MeasureOutput(ToolOutput):
    bounding_box_min: Triple
    bounding_box_max: Triple
    bounding_box_size: Triple
    volume_mm3: float
    surface_area_mm2: float
    centre_of_mass: Triple
    solid_count: int
    is_valid: bool
    face_counts: dict[str, int] = Field(description="Number of faces per surface type.")


class Measure(Tool[MeasureInput, MeasureOutput]):
    """Reports bounding box, volume, area, centre of mass and face counts."""

    @property
    def name(self) -> str:
        return "measure"

    @property
    def description(self) -> str:
        return (
            "Measure a solid: bounding box, volume (mm^3), surface area (mm^2), centre of "
            "mass, number of solids, validity, and face counts by surface type "
            "(plane, cylinder, cone, sphere, torus, bspline, other)."
        )

    @property
    def input_model(self) -> type[MeasureInput]:
        return MeasureInput

    def run(self, args: MeasureInput) -> MeasureOutput:
        model = self.context.handles.load(args.handle)
        box = model.bounding_box
        return MeasureOutput(
            bounding_box_min=box.min,
            bounding_box_max=box.max,
            bounding_box_size=box.size,
            volume_mm3=model.volume,
            surface_area_mm2=model.surface_area,
            centre_of_mass=model.centre_of_mass,
            solid_count=model.solid_count,
            is_valid=model.is_valid,
            face_counts=model.face_type_counts(),
        )
