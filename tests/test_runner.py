from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from frontiercad.harness.base import FatalHarnessError, StopReason, TokenUsage, Trajectory
from frontiercad.runner import (
    Redactor,
    RolloutRecord,
    RunManifest,
    Runner,
    RunStore,
    RunStoreError,
    RunSummary,
    Timings,
    deliverable_path,
    derive_seed,
    program_path,
)
from frontiercad.runner.records import Limits
from frontiercad.tasks.sources import DirectorySource, TaskSource
from tests.conftest import SAMPLE_TASK_ID, SAMPLES_DIR
from tests.fakes import FakeSandbox, ScriptedHarness
from tests.test_tasks import write_task_dir

SECRET = "sk-ant-oat01-SUPER-SECRET-VALUE-42"


def manifest(**overrides: object) -> RunManifest:
    fields: dict[str, object] = {
        "benchmark_version": "0.1.0",
        "bundle_name": "samples",
        "bundle_checksum": "a" * 64,
        "harness": "scripted",
        "model": "scripted-model",
        "effort": "low",
        "attempts": 2,
        "seed": 0,
        "limits": Limits(max_turns=30, max_output_tokens=32000),
    }
    return RunManifest.model_validate(fields | overrides)


def record(task_id: str = "t", attempt: int = 1, text: str = "hello") -> RolloutRecord:
    from frontiercad.harness.base import TrajectoryStep

    return RolloutRecord(
        task_id=task_id,
        attempt=attempt,
        harness="scripted",
        model="m",
        effort=None,
        seed=1,
        trajectory=Trajectory(
            steps=(TrajectoryStep(role="assistant", text=text),),
            usage=TokenUsage(output_tokens=1),
            turns=1,
            stop_reason=StopReason.COMPLETED,
        ),
        timings=Timings(
            started_at="2026-01-01T00:00:00+00:00", sandbox_start_s=1, agent_s=2, total_s=3
        ),
        tokens=TokenUsage(output_tokens=1),
        deliverable=None,
    )


@pytest.fixture
def staged_deliverable(tmp_path: Path, reference_step: Path) -> Path:
    """The reference part under the name the sandbox expects for a deliverable."""
    path = tmp_path / "staged" / "result.step"
    path.parent.mkdir()
    path.write_bytes(reference_step.read_bytes())
    return path


class TestDeriveSeed:
    def test_is_deterministic_and_distinct(self) -> None:
        assert derive_seed(0, "task", 1) == derive_seed(0, "task", 1)
        seeds = {derive_seed(s, t, a) for s in (0, 1) for t in ("a", "b") for a in (1, 2)}
        assert len(seeds) == 8
        assert all(0 <= seed < 2**32 for seed in seeds)


class TestRedactor:
    def test_scrubs_every_occurrence(self) -> None:
        redactor = Redactor([SECRET, "another-secret-value"])
        text = f"a {SECRET} b another-secret-value c {SECRET}"
        assert redactor.scrub(text) == "a [REDACTED] b [REDACTED] c [REDACTED]"

    def test_ignores_short_values_and_handles_overlap(self) -> None:
        assert Redactor(["abc", ""]).scrub("abc") == "abc"
        assert Redactor(["secret-12", "secret-1234"]).scrub("x secret-1234") == "x [REDACTED]"

    def test_from_environment(self) -> None:
        redactor = Redactor.from_environment(
            ["A_TOKEN", "UNSET"], {"A_TOKEN": SECRET, "OTHER": "zzzzzzzzzz"}
        )
        assert redactor.scrub(f"{SECRET} zzzzzzzzzz") == "[REDACTED] zzzzzzzzzz"


class TestRunStore:
    def test_open_creates_and_rechecks_the_manifest(self, tmp_path: Path) -> None:
        store = RunStore(tmp_path / "run")
        store.open(manifest())
        assert (store.deliverables_dir / "manifest.json").is_file()
        store.open(manifest())
        with pytest.raises(RunStoreError, match="different configuration"):
            store.open(manifest(model="other-model"))

    def test_append_and_read_back(self, tmp_path: Path) -> None:
        store = RunStore(tmp_path)
        assert store.records() == []
        assert store.completed() == set()
        store.append(record("a", 1))
        store.append(record("a", 2))
        assert store.completed() == {("a", 1), ("a", 2)}
        assert len(store.records_path.read_text().splitlines()) == 2
        assert all(isinstance(r, RolloutRecord) for r in store.records())

    def test_secrets_are_scrubbed_on_write(self, tmp_path: Path) -> None:
        store = RunStore(tmp_path, Redactor([SECRET]))
        store.append(record(text=f"the token is {SECRET}"))
        raw = store.records_path.read_text()
        assert SECRET not in raw
        assert "[REDACTED]" in raw

    def test_corrupt_records_are_reported(self, tmp_path: Path) -> None:
        store = RunStore(tmp_path)
        store.records_path.write_text('{"not": "a record"}\n')
        with pytest.raises(RunStoreError, match=r"rollouts\.jsonl:1"):
            store.records()

    def test_deliverable_path_layout(self, tmp_path: Path) -> None:
        assert deliverable_path(tmp_path, "task-a", 2) == tmp_path / "task-a" / "attempt_2.step"

    def test_models_validate(self) -> None:
        with pytest.raises(ValidationError):
            manifest(attempts=0)
        with pytest.raises(ValidationError):
            Limits(max_turns=0, max_output_tokens=1)


class TestRunner:
    def runner(
        self,
        source: TaskSource,
        harness: ScriptedHarness,
        tmp_path: Path,
        attempts: int = 2,
        redactor: Redactor | None = None,
    ) -> tuple[Runner, FakeSandbox, RunStore, list[str]]:
        sandbox = FakeSandbox(tmp_path / "sandboxes")
        store = RunStore(tmp_path / "run", redactor)
        store.open(manifest(attempts=attempts))
        lines: list[str] = []
        runner = Runner(
            source, harness, sandbox, store, attempts=attempts, seed=5, report=lines.append
        )
        return runner, sandbox, store, lines

    def test_runs_every_attempt_and_records_it(
        self, sample_source: TaskSource, staged_deliverable: Path, tmp_path: Path
    ) -> None:
        harness = ScriptedHarness(staged_deliverable)
        runner, sandbox, store, lines = self.runner(sample_source, harness, tmp_path)
        summary = runner.run()

        assert summary == RunSummary(completed=2, skipped=0)
        assert summary.finished
        # one fresh sandbox per rollout, each destroyed, never two at once
        assert (sandbox.starts, sandbox.stops) == (2, 2)
        assert not sandbox.running
        records = store.records()
        assert [(r.task_id, r.attempt) for r in records] == [
            (SAMPLE_TASK_ID, 1),
            (SAMPLE_TASK_ID, 2),
        ]
        for rollout in records:
            assert rollout.harness == "scripted"
            assert rollout.model == "scripted-model"
            assert rollout.effort == "low"
            assert rollout.seed == derive_seed(5, SAMPLE_TASK_ID, rollout.attempt)
            assert rollout.tokens == TokenUsage(input_tokens=10, output_tokens=5)
            assert rollout.trajectory.steps[0].text == "done"
            assert rollout.timings.total_s >= rollout.timings.agent_s >= 0
            saved = rollout.deliverable
            assert saved is not None
            assert saved == f"deliverables/{SAMPLE_TASK_ID}/attempt_{rollout.attempt}.step"
            assert (store.directory / saved).read_bytes() == staged_deliverable.read_bytes()
        assert harness.seeds == [r.seed for r in records]
        assert len(lines) == 2
        assert all("5 output tokens, deliverable saved" in line for line in lines)

    def test_going_over_the_token_budget_is_flagged_and_still_recorded(
        self, sample_source: TaskSource, staged_deliverable: Path, tmp_path: Path
    ) -> None:
        harness = ScriptedHarness(staged_deliverable)
        harness.usage = TokenUsage(input_tokens=10, output_tokens=10**9)
        runner, _, store, lines = self.runner(sample_source, harness, tmp_path, attempts=1)
        assert runner.run() == RunSummary(completed=1, skipped=0)
        assert "(over the budget of " in lines[0]
        assert store.records()[0].deliverable is not None

    def test_record_lines_have_the_documented_fields(
        self, sample_source: TaskSource, staged_deliverable: Path, tmp_path: Path
    ) -> None:
        runner, _, store, _ = self.runner(
            sample_source, ScriptedHarness(staged_deliverable), tmp_path, 1
        )
        runner.run()
        line = json.loads(store.records_path.read_text())
        assert set(line) == {
            "task_id", "attempt", "harness", "model", "effort", "seed",
            "trajectory", "timings", "tokens", "deliverable",
        }  # fmt: skip

    def test_missing_deliverable_is_recorded_as_such(
        self, sample_source: TaskSource, tmp_path: Path
    ) -> None:
        runner, _, store, _ = self.runner(
            sample_source, ScriptedHarness(None), tmp_path, attempts=1
        )
        assert runner.run().completed == 1
        assert store.records()[0].deliverable is None
        assert not deliverable_path(store.deliverables_dir, SAMPLE_TASK_ID, 1).exists()

    def test_a_program_task_saves_the_python_file(self, tmp_path: Path) -> None:
        directory = write_task_dir(tmp_path / "tasks")
        task = json.loads((directory / "task.json").read_text())
        task["tool_allowlist"] = ["run_code", "submit_program"]
        (directory / "task.json").write_text(json.dumps(task))
        program = tmp_path / "program.py"
        program.write_text("print('built')\n")
        runner, _, store, lines = self.runner(
            DirectorySource(tmp_path / "tasks"), ScriptedHarness(program), tmp_path, attempts=1
        )
        assert runner.run().completed == 1
        saved = program_path(store.deliverables_dir, "demo", 1)
        assert saved.name == "attempt_1.py"
        assert saved.read_text() == "print('built')\n"
        assert store.records()[0].deliverable == "deliverables/demo/attempt_1.py"
        assert not deliverable_path(store.deliverables_dir, "demo", 1).exists()
        assert "deliverable saved" in lines[-1]

    def test_resume_skips_recorded_rollouts(
        self, sample_source: TaskSource, staged_deliverable: Path, tmp_path: Path
    ) -> None:
        first = ScriptedHarness(staged_deliverable)
        runner, _, store, _ = self.runner(sample_source, first, tmp_path)
        runner.run()

        second = ScriptedHarness(staged_deliverable)
        resumed, sandbox, _, lines = self.runner(sample_source, second, tmp_path)
        summary = resumed.run()
        assert summary == RunSummary(completed=0, skipped=2)
        assert second.runs == 0
        assert sandbox.starts == 0
        assert len(store.records()) == 2
        assert all("already recorded" in line for line in lines)

    def test_interrupt_then_restart_repeats_nothing_finished(
        self, sample_source: TaskSource, staged_deliverable: Path, tmp_path: Path
    ) -> None:
        interrupted = ScriptedHarness(staged_deliverable, raises=[None, KeyboardInterrupt()])
        runner, sandbox, store, _ = self.runner(sample_source, interrupted, tmp_path, attempts=3)
        with pytest.raises(KeyboardInterrupt):
            runner.run()
        # attempt 1 finished and is recorded; attempt 2 died and left no record
        assert store.completed() == {(SAMPLE_TASK_ID, 1)}
        assert (sandbox.starts, sandbox.stops) == (2, 2)
        assert not sandbox.running

        restarted = ScriptedHarness(staged_deliverable)
        runner, _, store, _ = self.runner(sample_source, restarted, tmp_path, attempts=3)
        assert runner.run() == RunSummary(completed=2, skipped=1)
        assert restarted.runs == 2
        assert [r.attempt for r in store.records()] == [1, 2, 3]
        assert restarted.seeds == [derive_seed(5, SAMPLE_TASK_ID, a) for a in (2, 3)]

    def test_fatal_error_stops_cleanly_without_recording_the_attempt(
        self, sample_source: TaskSource, staged_deliverable: Path, tmp_path: Path
    ) -> None:
        harness = ScriptedHarness(
            staged_deliverable, raises=[None, FatalHarnessError("usage limit reached")]
        )
        runner, sandbox, store, _ = self.runner(sample_source, harness, tmp_path, attempts=3)
        summary = runner.run()
        assert summary.completed == 1
        assert not summary.finished
        assert summary.stopped_early == "usage limit reached"
        assert harness.runs == 2  # the third attempt was never started
        assert store.completed() == {(SAMPLE_TASK_ID, 1)}
        assert (sandbox.starts, sandbox.stops) == (2, 2)
        assert not deliverable_path(store.deliverables_dir, SAMPLE_TASK_ID, 2).exists()

    def test_secrets_never_reach_the_records(
        self, sample_source: TaskSource, staged_deliverable: Path, tmp_path: Path
    ) -> None:
        harness = ScriptedHarness(staged_deliverable, text=f"I found the token {SECRET}")
        runner, _, store, _ = self.runner(
            sample_source, harness, tmp_path, attempts=1, redactor=Redactor([SECRET])
        )
        runner.run()
        for path in store.directory.rglob("*"):
            if path.is_file():
                assert SECRET.encode() not in path.read_bytes(), path

    def test_attempts_must_be_positive(self, sample_source: TaskSource, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="at least 1"):
            Runner(
                sample_source, ScriptedHarness(None), FakeSandbox(tmp_path), RunStore(tmp_path), 0
            )


class TestHiddenFilesAreNeverSentToTheSandbox:
    """The runner hands a sandbox the task's inputs and nothing else."""

    def test_only_input_files_are_copied_in(
        self, sample_source: TaskSource, staged_deliverable: Path, tmp_path: Path
    ) -> None:
        sandbox = FakeSandbox(tmp_path / "sandboxes")
        store = RunStore(tmp_path / "run")
        store.open(manifest(attempts=1))
        Runner(sample_source, ScriptedHarness(None), sandbox, store, attempts=1).run()

        assert [destination for _, destination in sandbox.copied_in] == [
            "/workspace/mating_part.step"
        ]
        assert all("/hidden/" not in source for source, _ in sandbox.copied_in)
        hidden_dir = SAMPLES_DIR / SAMPLE_TASK_ID / "hidden"
        inputs = {p.read_bytes() for p in (SAMPLES_DIR / SAMPLE_TASK_ID / "inputs").iterdir()}
        hidden_only = {
            p.read_bytes()
            for p in hidden_dir.rglob("*")
            if p.is_file() and p.read_bytes() not in inputs
        }
        assert len(hidden_only) >= 3
        present = {p.read_bytes() for p in sandbox.all_files()}
        assert present == inputs
        assert not present & hidden_only

    def test_holds_for_a_plain_directory_source_too(self, tmp_path: Path) -> None:
        write_task_dir(tmp_path / "tasks")
        source = DirectorySource(tmp_path / "tasks")
        task = source.load_task("demo").model_copy(update={"tool_allowlist": ("run_code",)})
        sandbox = FakeSandbox(tmp_path / "sandboxes")
        sandbox.start(task)
        with source.inputs("demo") as inputs:
            sandbox.copy_in(inputs, "/workspace")
        assert [p.name for p in sandbox.all_files()] == ["a.step"]
        assert all(b"hidden answer" not in p.read_bytes() for p in sandbox.all_files())
