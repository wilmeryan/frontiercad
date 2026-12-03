"""submit_program: hand in a program as the final answer, once."""

from __future__ import annotations

import shutil

from pydantic import Field

from frontiercad.tools.base import PROGRAM_NAME, Tool, ToolError, ToolInput, ToolOutput

MAX_PROGRAM_BYTES = 1024 * 1024


class SubmitProgramInput(ToolInput):
    path: str = Field(description="Workspace-relative path of the Python file to hand in.")


class SubmitProgramOutput(ToolOutput):
    path: str
    size_bytes: int
    submitted: bool = True


class SubmitProgram(Tool[SubmitProgramInput, SubmitProgramOutput]):
    """Copies one Python file to the output directory and ends the task. The file is
    not run or checked here: what it must do is the task's to say."""

    @property
    def name(self) -> str:
        return "submit_program"

    @property
    def description(self) -> str:
        return (
            "Hand in one Python file as your final answer. This can be done once: it ends "
            "the task, and every tool refuses afterwards. The file is not run here and "
            "nothing is reported about whether it passes."
        )

    @property
    def input_model(self) -> type[SubmitProgramInput]:
        return SubmitProgramInput

    def run(self, args: SubmitProgramInput) -> SubmitProgramOutput:
        source = self.context.resolve_in_workspace(args.path)
        if not source.is_file():
            raise ToolError(f"no such file: {args.path!r}")
        if source.suffix != ".py":
            raise ToolError("the program must be one .py file")
        size = source.stat().st_size
        if not 0 < size <= MAX_PROGRAM_BYTES:
            raise ToolError(f"the program must be 1 to {MAX_PROGRAM_BYTES} bytes, not {size}")
        self.context.output_dir.mkdir(parents=True, exist_ok=True)
        target = self.context.output_dir / PROGRAM_NAME
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
        self.context.mark_submitted()
        return SubmitProgramOutput(
            path=target.relative_to(self.context.workspace).as_posix(), size_bytes=size
        )
