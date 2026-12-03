"""export_step: write the deliverable."""

from __future__ import annotations

from pydantic import Field

from frontiercad.tools.base import Tool, ToolInput, ToolOutput


class ExportStepInput(ToolInput):
    handle: str = Field(description="Handle returned by run_code.")
    filename: str = Field(
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,100}\.(step|stp)$",
        description="File name (no directories) ending in .step or .stp.",
    )


class ExportStepOutput(ToolOutput):
    path: str
    size_bytes: int


class ExportStep(Tool[ExportStepInput, ExportStepOutput]):
    """Writes a solid as a STEP file into the deliverable directory."""

    @property
    def name(self) -> str:
        return "export_step"

    @property
    def description(self) -> str:
        return (
            "Write a solid to /workspace/out/<filename> as a STEP file. This is how the "
            "deliverable is handed in; exporting again under the same name overwrites it."
        )

    @property
    def input_model(self) -> type[ExportStepInput]:
        return ExportStepInput

    def run(self, args: ExportStepInput) -> ExportStepOutput:
        model = self.context.handles.load(args.handle)
        self.context.output_dir.mkdir(parents=True, exist_ok=True)
        target = self.context.output_dir / args.filename
        model.to_step(target)
        return ExportStepOutput(
            path=target.relative_to(self.context.workspace).as_posix(),
            size_bytes=target.stat().st_size,
        )
