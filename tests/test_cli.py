from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from frontiercad.cli import COMMANDS, Command, build_parser, main
from frontiercad.results.schema import ResultFile
from frontiercad.runner.records import Limits, RunManifest, deliverable_path
from frontiercad.tasks.sources import TaskSource
from tests import solutions
from tests.conftest import REPO_ROOT, SAMPLE_TASK_ID, SAMPLES_DIR, StepBuilder
from tests.test_results import result_file, task_result
from tests.test_tasks import write_bundle


@pytest.fixture(autouse=True)
def in_repo_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)


def test_commands_and_parser() -> None:
    assert [c.name for c in COMMANDS] == [
        "run", "score", "validate-results", "verify-bundle", "release-check", "export-harbor",
    ]  # fmt: skip
    assert all(isinstance(c, Command) and c.summary for c in COMMANDS)
    args = build_parser().parse_args(
        ["run", "--source", "samples", "--harness", "claude-code", "--model", "sonnet", "--n", "2"]
    )
    assert (args.harness, args.model, args.n, args.seed) == ("claude-code", "sonnet", 2, 0)
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            ["run", "--source", "samples", "--harness", "bogus", "--model", "m"]
        )
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


class TestReleaseCheck:
    def test_passes_for_the_shipped_release(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["release-check", "0.1.0"]) == 0
        assert "match" in capsys.readouterr().out

    def test_fails_when_the_file_differs(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        data = json.loads((REPO_ROOT / "releases" / "0.1.0.json").read_text())
        data["scorer_digest"] = "0" * 64
        data["standard_prompt_sha256"] = "1" * 64
        (tmp_path / "0.1.0.json").write_text(json.dumps(data))
        assert main(["release-check", "0.1.0", "--releases-dir", str(tmp_path)]) == 1
        err = capsys.readouterr().err
        assert "scorer digest differs" in err
        assert "prompt hash differs" in err

    def test_unknown_version(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["release-check", "9.9.9"]) == 1
        assert "no release file" in capsys.readouterr().err


class TestVerifyBundle:
    def test_samples(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["verify-bundle", "samples"]) == 0
        assert "bundle samples 0.1.0: 1 task(s)" in capsys.readouterr().out

    def test_tampered_bundle(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        write_bundle(tmp_path)
        (tmp_path / "demo" / "task.json").write_text("{}")
        assert main(["verify-bundle", str(tmp_path)]) == 1
        assert "checksum" in capsys.readouterr().err

    def test_plain_directory_is_not_a_bundle(self, tmp_path: Path) -> None:
        assert main(["verify-bundle", str(tmp_path)]) == 1


class TestValidateResults:
    def write(self, tmp_path: Path, result: ResultFile) -> str:
        path = tmp_path / "results.json"
        path.write_text(result.model_dump_json())
        return str(path)

    def valid(self, sample_source: TaskSource) -> ResultFile:
        release = json.loads((REPO_ROOT / "releases" / "0.1.0.json").read_text())
        return result_file(
            task_result(SAMPLE_TASK_ID, 1.0, 0.0),
            bundle_checksum=sample_source.checksum,
            scorer_digest=release["scorer_digest"],
        )

    def test_valid(
        self, sample_source: TaskSource, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["validate-results", self.write(tmp_path, self.valid(sample_source))]) == 0
        assert "valid for release 0.1.0" in capsys.readouterr().out

    def test_release_mismatch(
        self, sample_source: TaskSource, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        result = self.valid(sample_source).model_copy(update={"scorer_digest": "f" * 64})
        assert main(["validate-results", self.write(tmp_path, result)]) == 1
        assert "scorer digest" in capsys.readouterr().err

    def test_schema_violation(
        self, sample_source: TaskSource, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        data = json.loads(self.valid(sample_source).model_dump_json())
        data["pass_at_n"] = 0.0
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(data))
        assert main(["validate-results", str(path)]) == 1
        assert "does not match the result schema" in capsys.readouterr().err


@pytest.mark.docker
class TestScore:
    def deliverables(self, tmp_path: Path, build_step: StepBuilder) -> Path:
        directory = tmp_path / "deliverables"
        target = deliverable_path(directory, SAMPLE_TASK_ID, 1)
        target.parent.mkdir(parents=True)
        shutil.copyfile(SAMPLES_DIR / SAMPLE_TASK_ID / "hidden" / "reference.step", target)
        shutil.copyfile(
            build_step(solutions.MISALIGNED_HOLES, "misaligned-holes.step"),
            deliverable_path(directory, SAMPLE_TASK_ID, 2),
        )
        return directory

    def test_scores_an_external_harness_folder_and_validates(
        self, tmp_path: Path, build_step: StepBuilder, capsys: pytest.CaptureFixture[str]
    ) -> None:
        out = tmp_path / "results.json"
        status = main(
            [
                "score", "--source", "samples",
                "--deliverables", str(self.deliverables(tmp_path, build_step)),
                "--out", str(out), "--model", "their-model", "--harness", "their-harness",
            ]
        )  # fmt: skip
        assert status == 0
        result = ResultFile.model_validate_json(out.read_bytes())
        assert (result.harness, result.model, result.attempts_per_task) == (
            "their-harness",
            "their-model",
            2,
        )
        assert [a.score for a in result.tasks[0].attempts] == [1.0, 0.0]
        assert (result.pass_at_1, result.pass_at_n) == (0.5, 1.0)
        assert main(["validate-results", str(out)]) == 0

    def test_uses_the_run_manifest_when_present(
        self, sample_source: TaskSource, tmp_path: Path, build_step: StepBuilder
    ) -> None:
        directory = self.deliverables(tmp_path, build_step)
        manifest = RunManifest(
            benchmark_version="0.1.0",
            bundle_name="samples",
            bundle_checksum=sample_source.checksum,
            harness="claude-code",
            model="manifest-model",
            effort="high",
            attempts=3,
            seed=0,
            limits=Limits(max_turns=30, max_output_tokens=32000),
        )
        (directory / "manifest.json").write_text(manifest.model_dump_json())
        out = tmp_path / "results.json"
        assert (
            main(
                [
                    "score",
                    "--source",
                    "samples",
                    "--deliverables",
                    str(directory),
                    "--out",
                    str(out),
                ]
            )
            == 0
        )
        result = ResultFile.model_validate_json(out.read_bytes())
        assert (result.harness, result.model, result.effort) == (
            "claude-code",
            "manifest-model",
            "high",
        )
        assert [a.status.value for a in result.tasks[0].attempts] == [
            "scored",
            "scored",
            "missing_deliverable",
        ]

    def test_needs_model_and_harness_without_a_manifest(
        self, tmp_path: Path, build_step: StepBuilder, capsys: pytest.CaptureFixture[str]
    ) -> None:
        directory = self.deliverables(tmp_path, build_step)
        assert (
            main(
                [
                    "score",
                    "--source",
                    "samples",
                    "--deliverables",
                    str(directory),
                    "--out",
                    str(tmp_path / "r.json"),
                ]
            )
            == 1
        )
        assert "--model and --harness" in capsys.readouterr().err


class TestRun:
    def test_missing_token_stops_before_any_rollout_is_recorded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        pytest.importorskip("docker")
        monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
        out = tmp_path / "run"
        status = main(
            [
                "run",
                "--source",
                "samples",
                "--harness",
                "claude-code",
                "--model",
                "sonnet",
                "--out",
                str(out),
            ]
        )
        captured = capsys.readouterr()
        if "not found" in captured.err or "Docker daemon" in captured.err:
            pytest.skip("Docker or the sandbox image is unavailable")
        assert status == 3
        assert "CLAUDE_CODE_OAUTH_TOKEN is not set" in captured.err
        assert not (out / "rollouts.jsonl").exists()

    def test_refuses_to_reuse_a_run_directory_with_other_settings(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
        out = str(tmp_path / "run")
        base = ["run", "--source", "samples", "--harness", "claude-code", "--out", out]
        main([*base, "--model", "sonnet"])
        capsys.readouterr()
        assert main([*base, "--model", "opus"]) == 1
        assert "different configuration" in capsys.readouterr().err
