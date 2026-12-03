"""The sample task: the reference scores 1.0 and each wrong solution fails its gate."""

from __future__ import annotations

from pathlib import Path

import pytest

from frontiercad.geometry import SolidModel
from frontiercad.tasks.sources import TaskSource
from frontiercad.tools.registry import ALL_TOOL_NAMES
from frontiercad.verifiers import GradeReport
from frontiercad.verifiers.grader import SKIPPED, Grader
from tests import solutions
from tests.conftest import SAMPLE_TASK_ID, SAMPLES_DIR, StepBuilder

GATE_ORDER = [
    "valid_solid",
    "fits_envelope",
    "enough_material",
    "mass_cap",
    "bolt_holes",
    "clears_mating_part",
]


def grade(source: TaskSource, candidate: Path) -> GradeReport:
    with source.hidden(SAMPLE_TASK_ID) as hidden:
        return Grader().grade(source.grader_config(SAMPLE_TASK_ID), candidate, hidden)


def first_failure(report: GradeReport) -> str:
    return next(r.name for r in report.results if not r.passed)


def test_task_definition(sample_source: TaskSource) -> None:
    task = sample_source.load_task(SAMPLE_TASK_ID)
    assert task.input_files == ("mating_part.step",)
    # Every tool but view_image, the analysis tools and the submit tools: no drawings,
    # no loads, and it is handed in by export_step.
    assert set(task.tool_allowlist) == set(ALL_TOOL_NAMES) - {
        "view_image",
        "analyse",
        "analysis_result",
        "submit",
        "submit_program",
    }
    config = sample_source.grader_config(SAMPLE_TASK_ID)
    assert [c.name for c in config.hard_gates] == GATE_ORDER
    assert [c.name for c in config.soft_checks] == ["simple_prismatic_part"]


def test_prompt_does_not_leak_the_hole_positions(sample_source: TaskSource) -> None:
    prompt = sample_source.load_task(SAMPLE_TASK_ID).prompt
    assert "45" not in prompt
    assert "25" not in prompt


def test_mating_part_matches_the_grader_config(sample_source: TaskSource) -> None:
    with sample_source.inputs(SAMPLE_TASK_ID) as inputs:
        mating = SolidModel.from_step(inputs / "mating_part.step")
    holes = sorted(
        (round(c.origin[0]), round(c.origin[1])) for c in mating.cylinder_faces() if c.is_hole
    )
    assert holes == [(-45, -25), (-45, 25), (45, -25), (45, 25)]
    assert mating.bounding_box.max[2] == pytest.approx(5.0)  # the boss rises above z = 0


def test_stored_reference_scores_one(sample_source: TaskSource, reference_step: Path) -> None:
    report = grade(sample_source, reference_step)
    assert report.score == 1.0
    assert all(r.passed for r in report.results)
    assert report.verifier_errors == ()


def test_reference_source_rebuilds_to_a_passing_part(
    sample_source: TaskSource, build_step: StepBuilder
) -> None:
    code = (SAMPLES_DIR / SAMPLE_TASK_ID / "hidden" / "reference.py").read_text()
    report = grade(sample_source, build_step(code, "reference-rebuilt.step"))
    assert report.score == 1.0


@pytest.mark.parametrize(
    ("code", "name", "failing_gate"),
    [
        (solutions.SOLID_BLOCK, "solid-block.step", "mass_cap"),
        (solutions.MISALIGNED_HOLES, "misaligned-holes.step", "bolt_holes"),
        (solutions.INTERFERING, "interfering.step", "clears_mating_part"),
    ],
)
def test_wrong_solutions_fail_the_expected_gate(
    sample_source: TaskSource, build_step: StepBuilder, code: str, name: str, failing_gate: str
) -> None:
    report = grade(sample_source, build_step(code, name))
    assert report.score == 0.0
    assert report.verifier_errors == ()
    assert first_failure(report) == failing_gate
    by_name = {r.name: r for r in report.results}
    index = GATE_ORDER.index(failing_gate)
    assert all(by_name[gate].passed for gate in GATE_ORDER[:index])
    assert all(by_name[gate].details == SKIPPED for gate in GATE_ORDER[index + 1 :])


def test_empty_file_fails_the_first_gate(sample_source: TaskSource, tmp_path: Path) -> None:
    candidate = tmp_path / "empty.step"
    candidate.write_text("")
    report = grade(sample_source, candidate)
    assert report.score == 0.0
    assert first_failure(report) == "valid_solid"
    assert report.verifier_errors == ()
