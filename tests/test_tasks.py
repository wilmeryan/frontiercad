from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from frontiercad.canary import CANARY_STRING
from frontiercad.tasks import (
    BundleError,
    BundleManifest,
    BundleSource,
    CheckSpec,
    Difficulty,
    DirectorySource,
    GraderConfig,
    Task,
    TaskSource,
    TaskSourceError,
    open_source,
    tree_checksum,
)
from frontiercad.tasks.models import TAG_EXPERIMENTAL, TAG_REAL_ASSEMBLY
from tests.conftest import SAMPLE_TASK_ID, SAMPLES_DIR


def make_task(**overrides: object) -> Task:
    fields: dict[str, object] = {
        "canary": CANARY_STRING,
        "id": "demo",
        "family": "demo-family",
        "difficulty": "easy",
        "prompt": "Make a box.",
        "input_files": ["a.step"],
        "tool_allowlist": ["run_code", "export_step"],
        "max_turns": 5,
        "max_output_tokens": 1000,
    }
    return Task.model_validate(fields | overrides)


def test_tags_default_to_none_and_must_be_unique_identifiers() -> None:
    assert make_task().tags == ()
    tagged = make_task(tags=[TAG_EXPERIMENTAL, "from-a-scan"])
    assert tagged.tags == ("experimental", "from-a-scan")
    with pytest.raises(ValidationError):
        make_task(tags=["experimental", "experimental"])
    with pytest.raises(ValidationError):
        make_task(tags=["Not An Identifier"])


def test_a_real_assembly_task_names_its_dataset() -> None:
    dataset = {
        "name": "odri-actuator",
        "url": "https://github.com/open-dynamic-robot-initiative/open_robot_actuator_hardware",
        "licence": "BSD-3-Clause",
        "revision": "master",
    }
    assert make_task().dataset is None
    task = make_task(tags=[TAG_EXPERIMENTAL, TAG_REAL_ASSEMBLY], dataset=dataset)
    assert task.dataset is not None
    assert task.dataset.name == "odri-actuator"
    with pytest.raises(ValidationError):
        make_task(tags=[TAG_REAL_ASSEMBLY])
    with pytest.raises(ValidationError):
        make_task(dataset=dataset | {"url": "ftp://example.org"})


def write_task_dir(root: Path, task_id: str = "demo") -> Path:
    """A minimal valid task directory under ``root``."""
    directory = root / task_id
    (directory / "inputs").mkdir(parents=True)
    (directory / "hidden").mkdir()
    (directory / "task.json").write_text(make_task(id=task_id).model_dump_json())
    (directory / "inputs" / "a.step").write_text("input")
    grader = {
        "canary": CANARY_STRING,
        "checks": [{"name": "valid", "verifier": "valid_solid", "hard_gate": True}],
    }
    (directory / "hidden" / "grader.json").write_text(json.dumps(grader))
    (directory / "hidden" / "secret.txt").write_text("hidden answer")
    return directory


def write_bundle(root: Path) -> Path:
    write_task_dir(root)
    manifest = {
        "canary": CANARY_STRING,
        "name": "demo-bundle",
        "version": "1.2.3",
        "checksum": tree_checksum(root),
    }
    (root / "bundle.json").write_text(json.dumps(manifest))
    return root


class TestTask:
    def test_valid_task(self) -> None:
        task = make_task()
        assert task.difficulty is Difficulty.EASY
        assert task.input_files == ("a.step",)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"canary": "wrong"},
            {"id": "Bad Id"},
            {"max_turns": 0},
            {"max_output_tokens": 0},
            {"tool_allowlist": []},
            {"tool_allowlist": ["run_code", "run_code"]},
            {"input_files": ["../escape.step"]},
            {"input_files": ["a.step", "a.step"]},
            {"difficulty": "impossible"},
            {"unexpected": 1},
        ],
    )
    def test_invalid_tasks_are_rejected(self, overrides: dict[str, object]) -> None:
        with pytest.raises(ValidationError):
            make_task(**overrides)


class TestGraderConfig:
    def spec(self, name: str, hard: bool = True) -> CheckSpec:
        return CheckSpec(name=name, verifier="valid_solid", hard_gate=hard)

    def test_gates_and_soft_checks_keep_their_order(self) -> None:
        config = GraderConfig(
            canary=CANARY_STRING,
            checks=(self.spec("a"), self.spec("b", hard=False), self.spec("c")),
        )
        assert [c.name for c in config.hard_gates] == ["a", "c"]
        assert [c.name for c in config.soft_checks] == ["b"]

    def test_check_spec_defaults_to_no_params(self) -> None:
        assert self.spec("a").params == {}

    def test_duplicate_names_are_rejected(self) -> None:
        with pytest.raises(ValidationError, match="unique"):
            GraderConfig(canary=CANARY_STRING, checks=(self.spec("a"), self.spec("a")))

    def test_needs_a_hard_gate_and_the_canary(self) -> None:
        with pytest.raises(ValidationError, match="hard gate"):
            GraderConfig(canary=CANARY_STRING, checks=(self.spec("a", hard=False),))
        with pytest.raises(ValidationError):
            GraderConfig(canary="nope", checks=(self.spec("a"),))


class TestBundleManifest:
    def test_valid_and_invalid(self) -> None:
        good = BundleManifest(canary=CANARY_STRING, name="b", version="0.1.0", checksum="a" * 64)
        assert good.name == "b"
        with pytest.raises(ValidationError):
            BundleManifest(canary=CANARY_STRING, name="b", version="0.1", checksum="a" * 64)
        with pytest.raises(ValidationError):
            BundleManifest(canary=CANARY_STRING, name="b", version="0.1.0", checksum="xyz")


class TestTreeChecksum:
    def test_changes_with_content_names_and_new_files(self, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("one")
        first = tree_checksum(tmp_path)
        assert first == tree_checksum(tmp_path)
        (tmp_path / "a.txt").write_text("two")
        second = tree_checksum(tmp_path)
        (tmp_path / "a.txt").rename(tmp_path / "b.txt")
        third = tree_checksum(tmp_path)
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "c.txt").write_text("")
        assert len({first, second, third, tree_checksum(tmp_path)}) == 4

    def test_ignores_the_manifest_itself(self, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("one")
        before = tree_checksum(tmp_path)
        (tmp_path / "bundle.json").write_text("{}")
        assert tree_checksum(tmp_path) == before


class TestDirectorySource:
    def test_loads_tasks_and_grader_config(self, tmp_path: Path) -> None:
        write_task_dir(tmp_path, "one")
        write_task_dir(tmp_path, "two")
        (tmp_path / "not-a-task").mkdir()
        source = DirectorySource(tmp_path)
        assert isinstance(source, TaskSource)
        assert source.task_ids() == ("one", "two")
        assert [t.id for t in source.tasks()] == ["one", "two"]
        assert source.grader_config("one").checks[0].verifier == "valid_solid"
        assert source.name == tmp_path.name
        assert source.checksum == tree_checksum(tmp_path)

    def test_inputs_holds_only_input_files(self, tmp_path: Path) -> None:
        write_task_dir(tmp_path)
        with DirectorySource(tmp_path).inputs("demo") as inputs:
            assert sorted(p.name for p in inputs.rglob("*")) == ["a.step"]

    def test_hidden_directory(self, tmp_path: Path) -> None:
        write_task_dir(tmp_path)
        with DirectorySource(tmp_path).hidden("demo") as hidden:
            assert (hidden / "secret.txt").read_text() == "hidden answer"

    def test_inputs_must_match_the_task_file(self, tmp_path: Path) -> None:
        directory = write_task_dir(tmp_path)
        (directory / "inputs" / "extra.step").write_text("surprise")
        with pytest.raises(TaskSourceError, match="inputs/"):
            DirectorySource(tmp_path).load_task("demo")

    def test_errors(self, tmp_path: Path) -> None:
        directory = write_task_dir(tmp_path)
        source = DirectorySource(tmp_path)
        with pytest.raises(TaskSourceError, match="unknown task"):
            source.load_task("nope")
        with pytest.raises(TaskSourceError, match="unknown task"):
            source.load_task("../demo")
        shutil.move(directory, tmp_path / "renamed")
        with pytest.raises(TaskSourceError, match="holds a task with id"):
            source.load_task("renamed")
        with pytest.raises(TaskSourceError):
            DirectorySource(tmp_path / "missing")


class TestBundleSource:
    def test_directory_bundle(self, tmp_path: Path) -> None:
        bundle = BundleSource(write_bundle(tmp_path))
        assert bundle.name == "demo-bundle"
        assert bundle.manifest.version == "1.2.3"
        assert bundle.checksum == tree_checksum(tmp_path)
        assert bundle.task_ids() == ("demo",)
        assert bundle.load_task("demo").id == "demo"
        assert bundle.grader_config("demo").checks
        with bundle.inputs("demo") as inputs, bundle.hidden("demo") as hidden:
            assert (inputs / "a.step").is_file()
            assert (hidden / "grader.json").is_file()

    @pytest.mark.parametrize("suffix", [".tar", ".tar.gz", ".tgz"])
    def test_tarball_bundle(self, tmp_path: Path, suffix: str) -> None:
        directory = write_bundle(tmp_path / "bundle")
        tarball = tmp_path / f"bundle{suffix}"
        BundleSource.pack(directory, tarball)
        bundle = BundleSource(tarball)
        assert bundle.task_ids() == ("demo",)
        assert bundle.checksum == tree_checksum(directory)

    def test_pack_is_deterministic(self, tmp_path: Path) -> None:
        directory = write_bundle(tmp_path / "bundle")
        BundleSource.pack(directory, tmp_path / "one.tar")
        BundleSource.pack(directory, tmp_path / "two.tar")
        assert (tmp_path / "one.tar").read_bytes() == (tmp_path / "two.tar").read_bytes()

    def test_tampering_fails_verification(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        (tmp_path / "demo" / "hidden" / "secret.txt").write_text("changed")
        with pytest.raises(BundleError, match="checksum"):
            BundleSource(tmp_path)

    def test_added_file_fails_verification(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        (tmp_path / "demo" / "extra.txt").write_text("")
        with pytest.raises(BundleError, match="checksum"):
            BundleSource(tmp_path)

    def test_tampered_tarball_fails_verification(self, tmp_path: Path) -> None:
        directory = write_bundle(tmp_path / "bundle")
        (directory / "demo" / "task.json").write_text(make_task(prompt="other").model_dump_json())
        BundleSource.pack(directory, tmp_path / "bundle.tar")
        with pytest.raises(BundleError, match="checksum"):
            BundleSource(tmp_path / "bundle.tar")

    def test_missing_or_invalid_manifest(self, tmp_path: Path) -> None:
        write_task_dir(tmp_path)
        with pytest.raises(BundleError, match=r"bundle\.json"):
            BundleSource(tmp_path)
        (tmp_path / "bundle.json").write_text("{}")
        with pytest.raises(BundleError, match="invalid"):
            BundleSource(tmp_path)
        with pytest.raises(BundleError):
            BundleSource(tmp_path / "nothing-here")

    def test_is_bundle(self, tmp_path: Path) -> None:
        assert not BundleSource.is_bundle(tmp_path)
        write_bundle(tmp_path)
        assert BundleSource.is_bundle(tmp_path)


class TestOpenSource:
    def test_picks_the_implementation(self, tmp_path: Path) -> None:
        plain = tmp_path / "plain"
        write_task_dir(plain)
        assert isinstance(open_source(plain), DirectorySource)
        assert isinstance(open_source(write_bundle(tmp_path / "bundle")), BundleSource)

    def test_samples_directory_is_a_verified_bundle(self) -> None:
        source = open_source(SAMPLES_DIR)
        assert isinstance(source, BundleSource)
        assert source.name == "samples"
        assert source.task_ids() == (SAMPLE_TASK_ID,)
