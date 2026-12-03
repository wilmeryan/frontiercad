"""analyse and analysis_result: a linear-elastic load analysis of a solid, a limited
number of times per task.

An analysis can take seconds or the better part of an hour, so ``analyse`` does not hold
the agent for it: it waits as long as it is told to and otherwise hands back a ticket,
which ``analysis_result`` redeems while the agent gets on with something else.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from frontiercad.tools.base import Tool, ToolContext, ToolError, ToolInput, ToolOutput

Vec3 = tuple[float, float, float]


class Box(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min: Vec3
    max: Vec3


class Load(BaseModel):
    model_config = ConfigDict(extra="forbid")

    region: Box = Field(description="The force is shared by the part's material in this box.")
    force_n: Vec3


class LoadCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    loads: tuple[Load, ...] = Field(min_length=1, description="Loads that act together.")


class AnalyseInput(ToolInput):
    handle: str = Field(description="Handle returned by run_code.")
    youngs_modulus_mpa: float = Field(gt=0.0)
    poisson_ratio: float = Field(ge=0.0, lt=0.5)
    mesh_size_mm: float = Field(ge=0.5, description="Size of the ten-node tetrahedra.")
    supports: tuple[Box, ...] = Field(
        min_length=1, description="Material inside these boxes is held fixed."
    )
    load_cases: tuple[LoadCase, ...] = Field(
        min_length=1, max_length=16, description="Each case is solved separately."
    )
    stress: bool = Field(default=False, description="Also report each case's stress.")
    buckling: bool = Field(default=False, description="Also report each case's buckling factor.")
    allow_slow: bool = Field(
        default=False,
        description="Solve even if the mesh has more than 60,000 nodes. Without it such "
        "a mesh is refused at once, at no cost, with its node count.",
    )
    wait_s: float = Field(
        default=60.0,
        ge=0.0,
        description="How long this call waits for the result before returning a ticket.",
    )


class ResultInput(ToolInput):
    ticket: str = Field(pattern="^[0-9a-f]{32}$", description="Ticket returned by analyse.")
    wait_s: float = Field(default=60.0, ge=0.0, description="How long this call waits.")


class LoadResult(BaseModel):
    displacement_mm: Vec3 = Field(description="Mean displacement of the loaded material.")
    moved_mm: float


class CaseResult(BaseModel):
    name: str
    loads: tuple[LoadResult, ...] | None = Field(
        description="One entry per load; null when a load of the case met no free material."
    )
    stress_mpa: float | None = Field(
        default=None,
        description="Von Mises stress that 99% of the part's volume stays under, if asked for.",
    )
    buckling_factor: float | None = Field(
        default=None,
        description="Factor on the case's loads at which the part buckles, if asked for; "
        "null also when it does not buckle under loads in this direction.",
    )


class AnalyseOutput(ToolOutput):
    """``status`` is "done", with everything filled in, or "running", with only the ticket."""

    status: Literal["done", "running"]
    ticket: str = Field(description="Give this to analysis_result while status is running.")
    runs_left: int | None = Field(default=None, description="Analyses this task still allows.")
    volume_mm3: float | None = None
    nodes: int | None = Field(default=None, description="Nodes in the mesh.")
    seconds: float | None = Field(default=None, description="How long the analysis took.")
    cases: tuple[CaseResult, ...] = ()
    problems: tuple[str, ...] = ()


TIMING = (
    "How long an analysis takes depends on the mesh, and the result says how many nodes "
    "the mesh had and how many seconds it took. Up to 60,000 nodes it is typically "
    "seconds to a few minutes. Above that a slower solver with less memory is used and "
    "it can take half an hour or more, so such a mesh is refused at once, using no "
    "run, unless allow_slow is set; curved surfaces and thin features make the "
    "mesher refine, so a larger mesh size or simpler shapes bring the count down. "
    "Analyses are solved one at a time in the order asked, and one that has started "
    "cannot be stopped."
)


def _collect(context: ToolContext, ticket: str, wait_s: float) -> AnalyseOutput:
    """The answer to ``ticket`` if it comes within ``wait_s``, and "running" if not."""
    directory = context.analysis_dir
    path = directory / "out" / f"{ticket}.json"
    deadline = time.monotonic() + min(wait_s, context.analysis_timeout_s)
    while not path.is_file():
        if not (directory / "in" / f"{ticket}.json").is_file() and not path.is_file():
            raise ToolError(f"no analysis has the ticket {ticket!r}, or its result was collected")
        if time.monotonic() >= deadline:
            return AnalyseOutput(status="running", ticket=ticket)
        time.sleep(0.2)
    answer = json.loads(path.read_text())
    path.unlink()
    if not answer["ok"]:
        raise ToolError(f"{answer['error']} (analyses left: {answer['runs_left']})")
    cases = tuple(
        CaseResult(
            name=name,
            loads=None
            if vectors is None
            else tuple(
                LoadResult(displacement_mm=tuple(v), moved_mm=sum(c * c for c in v) ** 0.5)
                for v in vectors
            ),
            stress_mpa=answer["stress_mpa"].get(name),
            buckling_factor=answer["buckling_factor"].get(name),
        )
        for name, vectors in answer["cases"].items()
    )
    return AnalyseOutput(
        status="done",
        ticket=ticket,
        runs_left=answer["runs_left"],
        volume_mm3=answer["volume_mm3"],
        nodes=answer["nodes"],
        seconds=answer["seconds"],
        cases=cases,
        problems=tuple(answer["problems"]),
    )


class Analyse(Tool[AnalyseInput, AnalyseOutput]):
    """Hands the solid to the analysis service that runs beside the sandbox. The service
    keeps the count of analyses used."""

    @property
    def name(self) -> str:
        return "analyse"

    @property
    def description(self) -> str:
        return (
            "Run a linear-elastic finite-element analysis of a solid: ten-node tetrahedra "
            "of the size you give, material in the support boxes held fixed, each load's "
            "force shared by the material in its box. Lengths in mm, forces in N, modulus "
            "in MPa. Returns the mean displacement of each load's material and, when asked "
            "for, each case's stress (the von Mises stress that 99% of the part's volume "
            "stays under, so that the peaks at held and loaded nodes do not count) and its "
            "linear buckling factor. The call waits wait_s seconds; if the analysis is not "
            'done by then it returns status "running" and a ticket, the analysis carries '
            "on, and analysis_result collects it later, so you can work meanwhile. "
            + TIMING
            + " A task allows a fixed number of analyses; every analysis that returns "
            "results uses one, whether or not you collect them, one that fails uses none, "
            "and the number left is returned."
        )

    @property
    def input_model(self) -> type[AnalyseInput]:
        return AnalyseInput

    def run(self, args: AnalyseInput) -> AnalyseOutput:
        inbox = self.context.analysis_dir / "in"
        if not inbox.is_dir():
            raise ToolError("this task has no analysis service")
        model = self.context.handles.load(args.handle)
        ticket = uuid.uuid4().hex
        model.to_step(inbox / f"{ticket}.step")
        request = args.model_dump(mode="json", exclude={"handle", "wait_s"})
        partial = inbox / f"{ticket}.partial"
        partial.write_text(json.dumps(request))
        partial.replace(inbox / f"{ticket}.json")
        return _collect(self.context, ticket, args.wait_s)


class CollectAnalysis(Tool[ResultInput, AnalyseOutput]):
    """Collects an analysis that ``analyse`` did not wait for."""

    @property
    def name(self) -> str:
        return "analysis_result"

    @property
    def description(self) -> str:
        return (
            "Collect the result of an analysis started with analyse, by its ticket. Waits "
            'wait_s seconds and returns status "running" if it is still not done. A '
            "result can be collected once."
        )

    @property
    def input_model(self) -> type[ResultInput]:
        return ResultInput

    def run(self, args: ResultInput) -> AnalyseOutput:
        return _collect(self.context, args.ticket, args.wait_s)
