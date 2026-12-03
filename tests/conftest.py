"""Shared fixtures."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cadquery as cq
import docker
import docker.errors
import pytest

from frontiercad.results.grading import DEFAULT_GRADER_IMAGE
from frontiercad.sandbox.local_docker import DEFAULT_SANDBOX_IMAGE
from frontiercad.tasks.sources import BundleSource, TaskSource, open_source

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = REPO_ROOT / "samples"
SAMPLE_TASK_ID = "plate-hole-pattern"

StepBuilder = Callable[[str, str], Path]
ShapeWriter = Callable[[cq.Workplane, str], Path]


def _image_available(image: str) -> bool:
    try:
        client = docker.from_env()
    except docker.errors.DockerException:
        return False
    try:
        client.images.get(image)
    except docker.errors.DockerException:
        return False
    finally:
        client.close()
    return True


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip Docker tests when the daemon or the frontiercad images are not available."""
    if not any("docker" in item.keywords for item in items):
        return
    if _image_available(DEFAULT_SANDBOX_IMAGE) and _image_available(DEFAULT_GRADER_IMAGE):
        return
    skip = pytest.mark.skip(reason="Docker or the frontiercad images are unavailable (make images)")
    for item in items:
        if "docker" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def sample_source() -> TaskSource:
    source = open_source(SAMPLES_DIR)
    assert isinstance(source, BundleSource)
    return source


@pytest.fixture
def write_step(tmp_path: Path) -> ShapeWriter:
    """Export a CadQuery workplane to a STEP file in the test's temporary directory."""

    def write(shape: cq.Workplane, name: str) -> Path:
        path = tmp_path / name
        cq.exporters.export(shape, str(path))
        return path

    return write


@pytest.fixture(scope="session")
def build_step(tmp_path_factory: pytest.TempPathFactory) -> StepBuilder:
    """Run CadQuery source that assigns ``result`` and export it to a STEP file."""
    directory = tmp_path_factory.mktemp("built-steps")

    def build(code: str, name: str) -> Path:
        path = directory / name
        if not path.is_file():
            namespace: dict[str, object] = {}
            exec(code, namespace)
            result = namespace["result"]
            assert isinstance(result, cq.Workplane)
            cq.exporters.export(result, str(path))
        return path

    return build


@pytest.fixture(scope="session")
def reference_step() -> Path:
    return SAMPLES_DIR / SAMPLE_TASK_ID / "hidden" / "reference.step"
