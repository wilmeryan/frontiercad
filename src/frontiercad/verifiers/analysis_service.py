"""A metered load analysis for the agent: ``python -m frontiercad.verifiers.analysis_service``.

Runs beside the sandbox, in a container of its own, so that the count of analyses used
is out of the agent's reach. The two share one directory. A request is a STEP file and
a JSON file of the same stem under ``in/``; the answer appears under ``out/``. Each
request that is answered with displacements uses one analysis, and once ``limit`` have been used
every further request is refused.

The analysis is the one ``carries_loads`` runs, with the agent's own supports, loads and
mesh size. The grader's settings and limits are not here.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from frontiercad.geometry import GeometryError, SolidModel
from frontiercad.verifiers.base import CandidateError
from frontiercad.verifiers.loads import (
    ITERATIVE_ABOVE_NODES,
    Box,
    CarriesLoadsParams,
    Load,
    LoadCase,
    analysis,
)

POLL_INTERVAL_S = 0.5
STATUS_NAME = "status.json"
MIN_MESH_SIZE_MM = 0.5


class AnalysisCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    loads: tuple[Load, ...] = Field(min_length=1)


class AnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    youngs_modulus_mpa: float = Field(gt=0.0)
    poisson_ratio: float = Field(ge=0.0, lt=0.5)
    mesh_size_mm: float = Field(ge=MIN_MESH_SIZE_MM)
    supports: tuple[Box, ...] = Field(min_length=1)
    load_cases: tuple[AnalysisCase, ...] = Field(min_length=1)
    stress: bool = False
    buckling: bool = False
    allow_slow: bool = False


class AnalysisResult(BaseModel):
    """``cases`` maps each case to the mean displacement of each of its loads' material, or
    to ``None`` when one of its loads met no free material. ``stress_mpa`` and
    ``buckling_factor`` are filled in when the request asks for them, as ``carries_loads``
    measures them."""

    ok: bool
    error: str | None = None
    runs_left: int
    volume_mm3: float | None = None
    nodes: int | None = None
    seconds: float | None = None
    cases: dict[str, list[tuple[float, float, float]] | None] = Field(default_factory=dict)
    stress_mpa: dict[str, float | None] = Field(default_factory=dict)
    buckling_factor: dict[str, float | None] = Field(default_factory=dict)
    problems: list[str] = Field(default_factory=list)


Analyse = Callable[[Path, AnalysisRequest], AnalysisResult]


def analyse(step_path: Path, request: AnalysisRequest) -> AnalysisResult:
    """One analysis. ``runs_left`` is filled in by the caller."""
    volume = SolidModel.from_step(step_path).volume
    params = CarriesLoadsParams(
        youngs_modulus_mpa=request.youngs_modulus_mpa,
        poisson_ratio=request.poisson_ratio,
        density_kg_per_m3=1.0,  # not used: no mass is reported
        mesh_size_mm=request.mesh_size_mm,
        supports=request.supports,
        # The limit is not used either: displacements are reported, not judged.
        load_cases=tuple(
            LoadCase(name=c.name, loads=c.loads, max_deflection_mm=1.0) for c in request.load_cases
        ),
    )
    started = time.monotonic()
    found = analysis(
        step_path,
        params,
        stresses=request.stress,
        buckling=request.buckling,
        max_nodes=None if request.allow_slow else ITERATIVE_ABOVE_NODES,
    )
    cases = {
        name: None
        if vectors is None
        else [(float(v[0]), float(v[1]), float(v[2])) for v in vectors]
        for name, vectors in found.moved.items()
    }
    return AnalysisResult(
        ok=True,
        runs_left=0,
        volume_mm3=volume,
        nodes=found.nodes,
        seconds=round(time.monotonic() - started, 1),
        cases=cases,
        stress_mpa=found.stress,
        buckling_factor=found.buckling,
        problems=found.problems,
    )


@dataclass
class Meter:
    """How many analyses the task allows and how many have been used."""

    limit: int
    used: int = 0

    @property
    def left(self) -> int:
        return self.limit - self.used


def serve_pending(directory: Path, meter: Meter, run: Analyse = analyse) -> int:
    """Answer every request waiting under ``directory/in``. Returns how many were answered."""
    inbox, outbox = directory / "in", directory / "out"
    inbox.mkdir(exist_ok=True)
    outbox.mkdir(exist_ok=True)
    answered = 0
    for request_file in sorted(inbox.glob("*.json")):
        step_file = request_file.with_suffix(".step")
        result = _answer(request_file, step_file, meter, run)
        _write(outbox / request_file.name, result.model_dump_json())
        request_file.unlink(missing_ok=True)
        step_file.unlink(missing_ok=True)
        answered += 1
    _write(outbox / STATUS_NAME, json.dumps({"limit": meter.limit, "used": meter.used}))
    return answered


def _answer(request_file: Path, step_file: Path, meter: Meter, run: Analyse) -> AnalysisResult:
    def refused(reason: str) -> AnalysisResult:
        return AnalysisResult(ok=False, error=reason, runs_left=meter.left)

    try:
        request = AnalysisRequest.model_validate_json(request_file.read_text())
    except (ValidationError, OSError, ValueError) as exc:
        return refused(f"invalid request: {exc}")
    if not step_file.is_file():
        return refused("the request has no STEP file")
    if meter.left <= 0:
        return refused(f"all {meter.limit} analyses of this task have been used")
    try:
        result = run(step_file, request)
    except (GeometryError, CandidateError, RuntimeError, OSError) as exc:
        # A failure tells the agent nothing about its part, so it costs nothing.
        return refused(f"the analysis failed and used no run: {str(exc)[:1500]}")
    meter.used += 1
    return result.model_copy(update={"runs_left": meter.left})


def _write(path: Path, text: str) -> None:
    """Write so that a reader never sees half a file."""
    partial = path.with_suffix(".partial")
    partial.write_text(text)
    partial.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m frontiercad.verifiers.analysis_service")
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, required=True)
    args = parser.parse_args(argv)
    meter = Meter(limit=args.limit)
    while True:
        serve_pending(args.dir, meter)
        time.sleep(POLL_INTERVAL_S)


if __name__ == "__main__":
    raise SystemExit(main())
