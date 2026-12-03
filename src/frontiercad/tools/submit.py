"""submit: hand in the final answer, once."""

from __future__ import annotations

from pydantic import Field

from frontiercad.tools.base import DELIVERABLE_NAME, Tool, ToolInput, ToolOutput


class SubmitInput(ToolInput):
    handle: str = Field(description="Handle, returned by run_code, of the final part.")


class SubmitOutput(ToolOutput):
    path: str
    size_bytes: int
    submitted: bool = True


class Submit(Tool[SubmitInput, SubmitOutput]):
    """Writes the deliverable and ends the task: every later tool call is refused."""

    @property
    def name(self) -> str:
        return "submit"

    @property
    def description(self) -> str:
        return (
            "Hand in a solid as your final answer. This can be done once: it ends the task, "
            "and every tool refuses afterwards. Nothing is reported about whether the part "
            "passes."
        )

    @property
    def input_model(self) -> type[SubmitInput]:
        return SubmitInput

    def run(self, args: SubmitInput) -> SubmitOutput:
        model = self.context.handles.load(args.handle)
        self.context.output_dir.mkdir(parents=True, exist_ok=True)
        target = self.context.output_dir / DELIVERABLE_NAME
        model.to_step(target)
        self.context.mark_submitted()
        return SubmitOutput(
            path=target.relative_to(self.context.workspace).as_posix(),
            size_bytes=target.stat().st_size,
        )
