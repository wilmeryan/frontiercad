from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from frontiercad import BENCHMARK_VERSION
from frontiercad.harness.prompt import StandardPrompt
from frontiercad.results import (
    AttemptResult,
    AttemptStatus,
    DockerGradingBackend,
    GradingBackend,
    GradingError,
    InProcessGradingBackend,
    Release,
    ReleaseBundle,
    ReleaseChecker,
    ResultFile,
    ResultValidator,
    RunInfo,
    Scorer,
    ScoringError,
    TaskResult,
    load_release,
    pass_at_1,
    pass_at_n,
)
from frontiercad.runner.records import Limits, deliverable_path
from frontiercad.tasks.models import GraderConfig
from frontiercad.tasks.sources import TaskSource
from frontiercad.verifiers import CheckResult, GradeReport, scorer_digest
from tests import solutions
from tests.conftest import REPO_ROOT, SAMPLE_TASK_ID, StepBuilder

LIMITS = Limits(max_turns=30, max_output_tokens=32000)
INFO = RunInfo(
    model="some-model", harness="my-own-harness", effort="high", attempts=2, limits=LIMITS
)


def attempt(
    number: int, score: float | None, status: AttemptStatus = AttemptStatus.SCORED
) -> AttemptResult:
    return AttemptResult(attempt=number, status=status, score=score, checks=())


def task_result(task_id: str, *scores: float | None) -> TaskResult:
    return TaskResult(
        task_id=task_id,
        attempts=tuple(
            attempt(i, s, AttemptStatus.SCORED if s is not None else AttemptStatus.VERIFIER_ERROR)
            for i, s in enumerate(scores, start=1)
        ),
    )


def result_file(*tasks: TaskResult, **overrides: object) -> ResultFile:
    fields: dict[str, object] = {
        "benchmark_version": "0.1.0",
        "bundle_name": "samples",
        "bundle_checksum": "b" * 64,
        "scorer_digest": "c" * 64,
        "model": "m",
        "harness": "api",
        "effort": None,
        "limits": LIMITS,
        "attempts_per_task": len(tasks[0].attempts),
        "tasks": tasks,
        "pass_at_1": pass_at_1(tasks),
        "pass_at_n": pass_at_n(tasks),
    }
    return ResultFile.model_validate(fields | overrides)


class TestPassAtK:
    def test_pass_at_1_is_the_mean_attempt_pass_rate_per_task(self) -> None:
        tasks = [task_result("a", 1.0, 0.0), task_result("b", 0.0, 0.0), task_result("c", 1.0, 1.0)]
        assert pass_at_1(tasks) == pytest.approx((0.5 + 0.0 + 1.0) / 3)
        assert pass_at_n(tasks) == pytest.approx(2 / 3)

    def test_verifier_errors_are_left_out(self) -> None:
        tasks = [task_result("a", 1.0, None), task_result("b", None, None)]
        assert pass_at_1(tasks) == 1.0
        assert pass_at_n(tasks) == 1.0
        assert pass_at_1([task_result("b", None)]) == 0.0


class TestSchema:
    def test_attempt_status_and_score_must_agree(self) -> None:
        with pytest.raises(ValidationError):
            attempt(1, 0.5)
        with pytest.raises(ValidationError):
            attempt(1, 1.0, AttemptStatus.MISSING_DELIVERABLE)
        with pytest.raises(ValidationError):
            attempt(1, 0.0, AttemptStatus.VERIFIER_ERROR)
        with pytest.raises(ValidationError):
            attempt(1, None, AttemptStatus.SCORED)
        assert attempt(1, 0.0, AttemptStatus.MISSING_DELIVERABLE).score == 0.0

    def test_result_file_round_trips(self) -> None:
        result = result_file(task_result("a", 1.0, 0.0))
        assert ResultFile.model_validate_json(result.model_dump_json()) == result
        assert result.verifier_error_count() == 0

    def test_pass_rates_must_match_the_attempts(self) -> None:
        with pytest.raises(ValidationError, match="pass_at_1"):
            result_file(task_result("a", 1.0, 0.0), pass_at_1=1.0)
        with pytest.raises(ValidationError, match="pass_at_n"):
            result_file(task_result("a", 0.0, 0.0), pass_at_n=1.0)

    def test_attempt_numbering_and_task_ids_are_checked(self) -> None:
        with pytest.raises(ValidationError, match=r"attempts 1\.\.3"):
            result_file(task_result("a", 1.0, 0.0), attempts_per_task=3)
        with pytest.raises(ValidationError, match="unique"):
            result_file(task_result("a", 1.0), task_result("a", 1.0))
        with pytest.raises(ValidationError):
            result_file(task_result("a", 1.0), schema_version=99)
        with pytest.raises(ValidationError):
            result_file(task_result("a", 1.0), bundle_checksum="short")


class FixedBackend(GradingBackend):
    def __init__(self, report: GradeReport) -> None:
        self._report = report
        self.graded: list[Path] = []

    def grade(self, config: GraderConfig, candidate: Path, hidden_dir: Path) -> GradeReport:
        self.graded.append(candidate)
        return self._report


@pytest.fixture
def deliverables(tmp_path: Path, reference_step: Path, build_step: StepBuilder) -> Path:
    """Attempt 1 is the reference part; attempt 2 is the solid block."""
    directory = tmp_path / "deliverables"
    first = deliverable_path(directory, SAMPLE_TASK_ID, 1)
    first.parent.mkdir(parents=True)
    first.write_bytes(reference_step.read_bytes())
    block = build_step(solutions.SOLID_BLOCK, "solid-block.step")
    deliverable_path(directory, SAMPLE_TASK_ID, 2).write_bytes(block.read_bytes())
    return directory


class TestScorer:
    def test_scores_deliverables_from_any_harness(
        self, sample_source: TaskSource, deliverables: Path
    ) -> None:
        result = Scorer(sample_source, InProcessGradingBackend()).score(deliverables, INFO)
        assert result.benchmark_version == BENCHMARK_VERSION
        assert (result.bundle_name, result.bundle_checksum) == ("samples", sample_source.checksum)
        assert result.scorer_digest == scorer_digest()
        assert (result.model, result.harness, result.effort) == (
            "some-model",
            "my-own-harness",
            "high",
        )
        assert result.limits == LIMITS
        (task,) = result.tasks
        first, second = task.attempts
        assert (first.status, first.score) == (AttemptStatus.SCORED, 1.0)
        assert (second.status, second.score) == (AttemptStatus.SCORED, 0.0)
        assert len(first.checks) == len(sample_source.grader_config(SAMPLE_TASK_ID).checks)
        assert next(c.name for c in second.checks if not c.passed) == "mass_cap"
        assert result.pass_at_1 == 0.5
        assert result.pass_at_n == 1.0

    def test_missing_deliverable_is_a_failed_attempt(
        self, sample_source: TaskSource, deliverables: Path
    ) -> None:
        info = INFO.model_copy(update={"attempts": 3})
        result = Scorer(sample_source, InProcessGradingBackend()).score(deliverables, info)
        third = result.tasks[0].attempts[2]
        assert (third.status, third.score, third.checks) == (
            AttemptStatus.MISSING_DELIVERABLE,
            0.0,
            (),
        )
        assert result.pass_at_1 == pytest.approx(1 / 3)

    def test_verifier_error_is_not_a_failed_attempt(
        self, sample_source: TaskSource, deliverables: Path
    ) -> None:
        report = GradeReport(
            results=(
                CheckResult(name="valid_solid", passed=False, details="verifier error: boom"),
            ),
            score=None,
            verifier_errors=("valid_solid",),
            scorer_digest=scorer_digest(),
        )
        result = Scorer(sample_source, FixedBackend(report)).score(deliverables, INFO)
        statuses = [a.status for a in result.tasks[0].attempts]
        assert statuses == [AttemptStatus.VERIFIER_ERROR, AttemptStatus.VERIFIER_ERROR]
        assert [a.score for a in result.tasks[0].attempts] == [None, None]
        assert result.verifier_error_count() == 2
        assert result.tasks[0].attempts[0].verifier_errors == ("valid_solid",)

    def test_discover_attempts_and_default_limits(
        self, sample_source: TaskSource, deliverables: Path
    ) -> None:
        assert Scorer.discover_attempts(deliverables) == 2
        assert Scorer.discover_attempts(deliverables / "nothing") == 1
        assert Scorer(sample_source, InProcessGradingBackend()).default_limits() == LIMITS

    def test_rejects_unknown_tasks_and_missing_folders(
        self, sample_source: TaskSource, deliverables: Path
    ) -> None:
        scorer = Scorer(sample_source, InProcessGradingBackend())
        with pytest.raises(ScoringError, match="not found"):
            scorer.score(deliverables / "missing", INFO)
        (deliverables / "some-other-task").mkdir()
        with pytest.raises(ScoringError, match="not in the source"):
            scorer.score(deliverables, INFO)

    def test_run_info_validates(self) -> None:
        with pytest.raises(ValidationError):
            RunInfo(model="", harness="h", attempts=1, limits=LIMITS)
        with pytest.raises(ValidationError):
            RunInfo(model="m", harness="h", attempts=0, limits=LIMITS)


@pytest.mark.docker
class TestDockerGradingBackend:
    def test_matches_in_process_grading(
        self, sample_source: TaskSource, reference_step: Path, build_step: StepBuilder
    ) -> None:
        config = sample_source.grader_config(SAMPLE_TASK_ID)
        interfering = build_step(solutions.INTERFERING, "interfering.step")
        with sample_source.hidden(SAMPLE_TASK_ID) as hidden:
            for candidate, score in ((reference_step, 1.0), (interfering, 0.0)):
                in_container = DockerGradingBackend().grade(config, candidate, hidden)
                local = InProcessGradingBackend().grade(config, candidate, hidden)
                assert in_container.score == score
                assert [(r.name, r.passed) for r in in_container.results] == [
                    (r.name, r.passed) for r in local.results
                ]
                assert in_container.scorer_digest == scorer_digest()

    def test_missing_image_is_a_grading_error(
        self, sample_source: TaskSource, reference_step: Path
    ) -> None:
        config = sample_source.grader_config(SAMPLE_TASK_ID)
        with (
            sample_source.hidden(SAMPLE_TASK_ID) as hidden,
            pytest.raises(GradingError, match="not found"),
        ):
            DockerGradingBackend(image="frontiercad-no-such-grader:0").grade(
                config, reference_step, hidden
            )


def release(**overrides: object) -> Release:
    fields: dict[str, object] = {
        "version": "0.1.0",
        "limits": LIMITS,
        "standard_prompt_sha256": StandardPrompt.sha256(),
        "scorer_digest": scorer_digest(),
        "bundles": (ReleaseBundle(name="samples", checksum="b" * 64),),
    }
    return Release.model_validate(fields | overrides)


class TestRelease:
    def test_shipped_release_file_matches_this_checkout(self) -> None:
        shipped = load_release(REPO_ROOT / "releases", "0.1.0")
        assert ReleaseChecker(REPO_ROOT).check(shipped, "0.1.0") == []
        assert [b.name for b in shipped.bundles] == ["samples"]
        assert shipped.bundles[0].path == "samples"

    def test_checker_reports_each_difference(self, sample_source: TaskSource) -> None:
        checker = ReleaseChecker(REPO_ROOT)
        assert checker.check(release(), "0.1.0") == []
        assert "scorer digest differs" in checker.check(release(scorer_digest="0" * 64), "0.1.0")[0]
        assert (
            "prompt hash differs"
            in checker.check(release(standard_prompt_sha256="0" * 64), "0.1.0")[0]
        )
        assert "expected 0.2.0" in checker.check(release(), "0.2.0")[0]

        wrong_sum = (ReleaseBundle(name="samples", checksum="0" * 64, path="samples"),)
        assert "checksum differs" in checker.check(release(bundles=wrong_sum), "0.1.0")[0]
        wrong_name = (ReleaseBundle(name="other", checksum=sample_source.checksum, path="samples"),)
        assert "is named 'samples'" in checker.check(release(bundles=wrong_name), "0.1.0")[0]
        missing = (ReleaseBundle(name="x", checksum="0" * 64, path="no-such-dir"),)
        assert checker.check(release(bundles=missing), "0.1.0")

        good = (ReleaseBundle(name="samples", checksum=sample_source.checksum, path="samples"),)
        other_limits = Limits(max_turns=5, max_output_tokens=32000)
        problems = checker.check(release(bundles=good, limits=other_limits), "0.1.0")
        assert problems == [
            "task 'plate-hole-pattern' in bundle 'samples' does not use the release limits"
        ]

    def test_load_release_errors(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_release(tmp_path, "9.9.9")
        (tmp_path / "1.0.0.json").write_text(json.dumps({"version": "1.0.0"}))
        with pytest.raises(ValueError, match="invalid release file"):
            load_release(tmp_path, "1.0.0")


class TestResultValidator:
    def valid(self) -> ResultFile:
        return result_file(task_result("a", 1.0, 0.0), scorer_digest=scorer_digest())

    def test_valid_result(self) -> None:
        assert ResultValidator(release()).validate(self.valid()) == []

    def test_each_mismatch_is_reported(self) -> None:
        validator = ResultValidator(release())
        cases = {
            "benchmark_version": ("9.9.9", "is not release"),
            "scorer_digest": ("d" * 64, "scorer digest does not match"),
            "bundle_name": ("private-set", "not part of release"),
            "bundle_checksum": ("e" * 64, "checksum does not match"),
            "limits": (
                Limits(max_turns=99, max_output_tokens=32000),
                "differ from the release limits",
            ),
        }
        for field, (value, message) in cases.items():
            problems = validator.validate(self.valid().model_copy(update={field: value}))
            assert len(problems) == 1, field
            assert message in problems[0]

    def test_verifier_errors_make_a_result_invalid(self) -> None:
        result = result_file(task_result("a", 1.0, None), scorer_digest=scorer_digest())
        problems = ResultValidator(release()).validate(result)
        assert problems == [
            "1 attempt(s) have verifier errors; fix the grading set-up and score again"
        ]
