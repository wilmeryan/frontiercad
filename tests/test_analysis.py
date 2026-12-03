"""The metered analysis: the service that counts, the tool that asks, and the two together
in containers. Solving needs CalculiX (``ccx``), which the grader image has."""

from __future__ import annotations

import json
import shutil
import threading
from collections.abc import Generator
from pathlib import Path
from typing import Any

import cadquery as cq
import pytest
from pydantic import ValidationError

from frontiercad.canary import CANARY_STRING
from frontiercad.harbor import HarborExporter, HarborExportError
from frontiercad.sandbox.base import TOOL_CLIENT_COMMAND, ResourceLimits
from frontiercad.sandbox.local_docker import LocalDockerBackend
from frontiercad.tasks.models import Task
from frontiercad.tasks.sources import TaskSource
from frontiercad.tools import ToolContext, ToolError
from frontiercad.tools.analyse import Analyse, AnalyseInput, CollectAnalysis, ResultInput
from frontiercad.tools.run_code import RunCode, RunCodeInput
from frontiercad.verifiers import analysis_service
from frontiercad.verifiers.analysis_service import (
    AnalysisRequest,
    AnalysisResult,
    Meter,
    analyse,
    serve_pending,
)
from tests.conftest import SAMPLE_TASK_ID, ShapeWriter

needs_solver = pytest.mark.skipif(shutil.which("ccx") is None, reason="CalculiX is not installed")

# A 100 x 10 x 10 steel cantilever held at x = 0 with 100 N down on its tip.
BEAM_CODE = "import cadquery as cq\nresult = cq.Workplane('XY').box(100, 10, 10, centered=False)"
SETUP: dict[str, Any] = {
    "youngs_modulus_mpa": 200000.0,
    "poisson_ratio": 0.3,
    "mesh_size_mm": 5.0,
    "supports": [{"min": [0, 0, 0], "max": [0.1, 10, 10]}],
    "load_cases": [
        {
            "name": "tip",
            "loads": [
                {"region": {"min": [99, 0, 0], "max": [100, 10, 10]}, "force_n": [0, 0, -100]}
            ],
        }
    ],
}
TIP_THEORY_MM = 100.0 * 100.0**3 / (3 * 200000.0 * 10.0**4 / 12)


def task(**changes: Any) -> Task:
    fields: dict[str, Any] = {
        "canary": CANARY_STRING,
        "id": "beam",
        "family": "load-bearing",
        "difficulty": "hard",
        "prompt": "Design a beam.",
        "tool_allowlist": ["run_code", "analyse", "submit"],
        "max_turns": 10,
        "max_output_tokens": 1000,
        "analysis_runs": 2,
    }
    return Task.model_validate(fields | changes)


def canned(step_path: Path, request: AnalysisRequest) -> AnalysisResult:
    """Stands in for the solver: every load moves 1 mm down."""
    cases = {c.name: [(0.0, 0.0, -1.0)] * len(c.loads) for c in request.load_cases}
    return AnalysisResult(ok=True, runs_left=0, volume_mm3=10000.0, cases=cases)


def ask(directory: Path, stem: str, setup: object = SETUP, step: bool = True) -> None:
    (directory / "in").mkdir(exist_ok=True)
    if step:
        (directory / "in" / f"{stem}.step").write_text("a part")
    (directory / "in" / f"{stem}.json").write_text(json.dumps(setup))


def answer(directory: Path, stem: str) -> dict[str, Any]:
    return json.loads((directory / "out" / f"{stem}.json").read_text())


class TestTaskModel:
    def test_the_tool_and_its_allowance_go_together(self) -> None:
        assert task().analysis_runs == 2
        with pytest.raises(ValidationError, match="analysis_runs"):
            task(analysis_runs=None)
        with pytest.raises(ValidationError, match="analysis_runs"):
            task(tool_allowlist=["run_code", "submit"])
        with pytest.raises(ValidationError):
            task(analysis_runs=0)

    def test_a_task_without_the_tool_needs_no_allowance(self, sample_source: TaskSource) -> None:
        assert sample_source.load_task(SAMPLE_TASK_ID).analysis_runs is None

    def test_harbor_export_refuses_a_metered_task(self, tmp_path: Path) -> None:
        exporter = HarborExporter.__new__(HarborExporter)
        with pytest.raises(HarborExportError, match="analyse"):
            exporter.export_task(task(), tmp_path / "beam")


class TestService:
    def test_a_request_is_answered_and_counted(self, tmp_path: Path) -> None:
        meter = Meter(limit=2)
        ask(tmp_path, "a")
        assert serve_pending(tmp_path, meter, canned) == 1
        got = answer(tmp_path, "a")
        assert got["ok"] and got["runs_left"] == 1
        assert got["cases"] == {"tip": [[0.0, 0.0, -1.0]]}
        assert list((tmp_path / "in").iterdir()) == []
        assert json.loads((tmp_path / "out" / "status.json").read_text()) == {"limit": 2, "used": 1}

    def test_requests_beyond_the_limit_are_refused_without_solving(self, tmp_path: Path) -> None:
        solved: list[str] = []

        def counting(step_path: Path, request: AnalysisRequest) -> AnalysisResult:
            solved.append(step_path.stem)
            return canned(step_path, request)

        meter = Meter(limit=2)
        for stem in ("a", "b", "c"):
            ask(tmp_path, stem)
        serve_pending(tmp_path, meter, counting)
        assert solved == ["a", "b"]
        refused = answer(tmp_path, "c")
        assert not refused["ok"] and refused["runs_left"] == 0
        assert "all 2 analyses" in refused["error"]
        ask(tmp_path, "d")
        serve_pending(tmp_path, meter, counting)
        assert solved == ["a", "b"] and not answer(tmp_path, "d")["ok"]

    def test_a_malformed_request_costs_nothing(self, tmp_path: Path) -> None:
        meter = Meter(limit=1)
        ask(tmp_path, "a", setup={**SETUP, "supports": []})
        ask(tmp_path, "b", setup="not a setup")
        ask(tmp_path, "c", step=False)
        ask(tmp_path, "d", setup={**SETUP, "max_deflection_mm": 1.0})
        serve_pending(tmp_path, meter, canned)
        assert meter.used == 0
        assert "invalid request" in answer(tmp_path, "a")["error"]
        assert "invalid request" in answer(tmp_path, "b")["error"]
        assert "no STEP file" in answer(tmp_path, "c")["error"]
        assert "invalid request" in answer(tmp_path, "d")["error"]

    def test_an_analysis_that_fails_uses_no_run(self, tmp_path: Path) -> None:
        def broken(step_path: Path, request: AnalysisRequest) -> AnalysisResult:
            raise RuntimeError("CalculiX failed: singular matrix")

        meter = Meter(limit=1)
        ask(tmp_path, "a")
        serve_pending(tmp_path, meter, broken)
        got = answer(tmp_path, "a")
        assert not got["ok"] and "singular matrix" in got["error"]
        assert (meter.used, got["runs_left"]) == (0, 1)

    @needs_solver
    def test_the_analysis_agrees_with_beam_theory(self, write_step: ShapeWriter) -> None:
        beam = write_step(cq.Workplane("XY").box(100, 10, 10, centered=False), "beam.step")
        result = analyse(beam, AnalysisRequest.model_validate(SETUP))
        assert result.volume_mm3 == pytest.approx(10000.0)
        tip = result.cases["tip"]
        assert tip is not None
        assert -tip[0][2] == pytest.approx(TIP_THEORY_MM, rel=0.03)
        assert result.stress_mpa == {} and result.buckling_factor == {}

    @needs_solver
    def test_a_mesh_that_would_be_slow_is_refused_unless_allowed(
        self, write_step: ShapeWriter, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(analysis_service, "ITERATIVE_ABOVE_NODES", 50)
        beam = write_step(cq.Workplane("XY").box(100, 10, 10, centered=False), "beam.step")
        with pytest.raises(RuntimeError, match="more than 50"):
            analyse(beam, AnalysisRequest.model_validate(SETUP))
        allowed = analyse(beam, AnalysisRequest.model_validate({**SETUP, "allow_slow": True}))
        assert allowed.nodes is not None and allowed.nodes > 50

    @needs_solver
    def test_stress_and_buckling_are_reported_when_asked_for(self, write_step: ShapeWriter) -> None:
        beam = write_step(cq.Workplane("XY").box(100, 10, 10, centered=False), "beam.step")
        setup = {**SETUP, "stress": True, "buckling": True}
        result = analyse(beam, AnalysisRequest.model_validate(setup))
        # 0.863 of the stress at the root: what 99% of a bent beam's volume stays under.
        assert result.stress_mpa["tip"] == pytest.approx(0.863 * 6 * 100 * 100 / 10**3, rel=0.1)
        assert result.buckling_factor["tip"] is not None
        assert result.buckling_factor["tip"] > 100


class Service:
    """The service loop on a thread, with a canned solver."""

    def __init__(self, directory: Path, limit: int) -> None:
        self.meter = Meter(limit=limit)
        self._directory = directory
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        serve_pending(directory, self.meter, canned)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(0.05):
            serve_pending(self._directory, self.meter, canned)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()


@pytest.fixture
def context(tmp_path: Path) -> ToolContext:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return ToolContext(
        workspace=workspace,
        handle_dir=tmp_path / "handles",
        analysis_dir=tmp_path / "analysis",
        analysis_timeout_s=5.0,
    )


@pytest.fixture
def service(context: ToolContext) -> Generator[Service]:
    context.analysis_dir.mkdir()
    running = Service(context.analysis_dir, limit=2)
    yield running
    running.stop()


@pytest.fixture
def handle(context: ToolContext) -> str:
    output = RunCode(context).run(RunCodeInput(code=BEAM_CODE))
    assert output.handle is not None
    return output.handle


class TestTool:
    def test_returns_displacements_and_the_runs_left(
        self, context: ToolContext, service: Service, handle: str
    ) -> None:
        output = Analyse(context).run(AnalyseInput(handle=handle, **SETUP))
        assert output.status == "done" and output.runs_left == 1
        assert output.cases[0].name == "tip"
        assert output.cases[0].loads is not None
        assert output.cases[0].loads[0].displacement_mm == (0.0, 0.0, -1.0)
        assert output.cases[0].loads[0].moved_mm == pytest.approx(1.0)
        assert list((context.analysis_dir / "out").glob("*.json")) == [
            context.analysis_dir / "out" / "status.json"
        ]

    def test_refuses_once_the_allowance_is_used(
        self, context: ToolContext, service: Service, handle: str
    ) -> None:
        tool = Analyse(context)
        tool.run(AnalyseInput(handle=handle, **SETUP))
        assert tool.run(AnalyseInput(handle=handle, **SETUP)).runs_left == 0
        with pytest.raises(ToolError, match="all 2 analyses"):
            tool.run(AnalyseInput(handle=handle, **SETUP))
        assert service.meter.used == 2

    def test_a_task_without_the_service_says_so(self, context: ToolContext, handle: str) -> None:
        with pytest.raises(ToolError, match="no analysis service"):
            Analyse(context).run(AnalyseInput(handle=handle, **SETUP))

    def test_an_analysis_not_done_in_time_gives_a_ticket_and_carries_on(
        self, context: ToolContext, handle: str
    ) -> None:
        # Nobody is serving yet, as when an earlier analysis is still being solved.
        (context.analysis_dir / "in").mkdir(parents=True)
        started = Analyse(context).run(AnalyseInput(handle=handle, **SETUP, wait_s=0.3))
        assert started.status == "running" and started.cases == ()
        waiting = ResultInput(ticket=started.ticket, wait_s=0.0)
        assert CollectAnalysis(context).run(waiting).status == "running"

        serve_pending(context.analysis_dir, Meter(limit=2), canned)
        done = CollectAnalysis(context).run(waiting)
        assert done.status == "done" and done.runs_left == 1
        assert done.cases[0].loads is not None
        assert done.cases[0].loads[0].displacement_mm == (0.0, 0.0, -1.0)
        with pytest.raises(ToolError, match="was collected"):
            CollectAnalysis(context).run(waiting)

    def test_an_unknown_ticket_is_refused(self, context: ToolContext, service: Service) -> None:
        with pytest.raises(ToolError, match="no analysis has the ticket"):
            CollectAnalysis(context).run(ResultInput(ticket="0" * 32))

    def test_the_setup_is_validated_before_anything_is_sent(self) -> None:
        with pytest.raises(ValidationError):
            AnalyseInput(handle="s-1", **{**SETUP, "supports": []})
        with pytest.raises(ValidationError):
            AnalyseInput(handle="s-1", **{**SETUP, "mesh_size_mm": 0.1})
        with pytest.raises(ValidationError):
            AnalyseInput(handle="s-1", **SETUP, max_deflection_mm=1.0)


def call(sandbox: LocalDockerBackend, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    request = json.dumps({"name": name, "arguments": arguments})
    ran = sandbox.exec(
        [
            "sh",
            "-c",
            'printf %s "$REQUEST" > /tmp/r.json && exec "$@" call --request-file /tmp/r.json',
            "sh",
            *TOOL_CLIENT_COMMAND,
        ],
        env={"REQUEST": request},
        timeout_s=300,
    )
    assert ran.exit_code == 0, ran.stderr
    document = json.loads(ran.stdout)
    return {"is_error": document["is_error"], "text": document["content"][0]["text"]}


@pytest.mark.docker
def test_the_sandbox_gets_a_metered_analysis_it_cannot_reset() -> None:
    sandbox = LocalDockerBackend(limits=ResourceLimits(wall_clock_s=600))
    with sandbox.session(task(analysis_runs=1)):
        built = call(sandbox, "run_code", {"code": BEAM_CODE})
        handle = json.loads(built["text"])["handle"]
        first = call(sandbox, "analyse", {"handle": handle, **SETUP})
        assert not first["is_error"], first
        output = json.loads(first["text"])
        assert output["runs_left"] == 0
        assert -output["cases"][0]["loads"][0]["displacement_mm"][2] == pytest.approx(
            TIP_THEORY_MM, rel=0.03
        )
        # Wiping the shared directory does not bring the allowance back.
        sandbox.exec(["sh", "-c", "rm -rf /analysis/out/*"])
        second = call(sandbox, "analyse", {"handle": handle, **SETUP})
        assert second["is_error"] and "all 1 analyses" in second["text"]
