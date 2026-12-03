"""check_interference: overlap volume between a solid and STEP files in the workspace."""

from __future__ import annotations

from pydantic import BaseModel, Field

from frontiercad.tools.base import Tool, ToolError, ToolInput, ToolOutput

TOUCHING_VOLUME_MM3 = 1e-3


class CheckInterferenceInput(ToolInput):
    handle: str = Field(description="Handle returned by run_code.")
    other_paths: tuple[str, ...] = Field(
        min_length=1,
        max_length=16,
        description="STEP files to test against, as paths relative to /workspace.",
    )


class InterferenceEntry(BaseModel):
    path: str
    common_volume_mm3: float
    interferes: bool


class CheckInterferenceOutput(ToolOutput):
    results: tuple[InterferenceEntry, ...]
    any_interference: bool


class CheckInterference(Tool[CheckInterferenceInput, CheckInterferenceOutput]):
    """Computes pairwise common volumes with boolean intersections."""

    @property
    def name(self) -> str:
        return "check_interference"

    @property
    def description(self) -> str:
        return (
            "Compute the volume a solid shares with each of the given STEP files in "
            "/workspace. A pair interferes when the shared volume exceeds "
            f"{TOUCHING_VOLUME_MM3} mm^3; parts that only touch do not interfere."
        )

    @property
    def input_model(self) -> type[CheckInterferenceInput]:
        return CheckInterferenceInput

    def run(self, args: CheckInterferenceInput) -> CheckInterferenceOutput:
        from frontiercad.geometry import GeometryError, SolidModel

        model = self.context.handles.load(args.handle)
        entries: list[InterferenceEntry] = []
        for relative in args.other_paths:
            path = self.context.resolve_in_workspace(relative)
            try:
                volume = model.common_volume(SolidModel.from_step(path))
            except GeometryError as exc:
                raise ToolError(f"{relative}: {exc}") from exc
            entries.append(
                InterferenceEntry(
                    path=relative,
                    common_volume_mm3=volume,
                    interferes=volume > TOUCHING_VOLUME_MM3,
                )
            )
        return CheckInterferenceOutput(
            results=tuple(entries), any_interference=any(e.interferes for e in entries)
        )
