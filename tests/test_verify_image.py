"""The image self-test script is plain Python; its geometry check runs anywhere."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from tests.conftest import REPO_ROOT


@pytest.fixture(scope="module")
def verify_image() -> ModuleType:
    path = REPO_ROOT / "docker" / "verify_image.py"
    spec = importlib.util.spec_from_file_location("verify_image", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["verify_image"] = module
    spec.loader.exec_module(module)
    return module


def test_box_round_trip_reads_back_the_volume(verify_image: ModuleType) -> None:
    assert verify_image.ImageCheck.box_round_trip() == pytest.approx(6000.0)


def test_roles_require_and_forbid_the_right_things(verify_image: ModuleType) -> None:
    sandbox = verify_image.SandboxImageCheck()
    grader = verify_image.GraderImageCheck()
    assert "fastmcp" in sandbox.required_modules
    assert "frontiercad.verifiers" in sandbox.forbidden_modules
    assert "gmsh" in sandbox.forbidden_modules  # analysis is metered, through a tool
    assert "gmsh" in grader.required_modules
    assert {"fastmcp", "litellm", "frontiercad.harness", "frontiercad.tools"} <= set(
        grader.forbidden_modules
    )


def test_dockerfiles_pin_their_inputs() -> None:
    for name in ("sandbox.Dockerfile", "grader.Dockerfile"):
        text = (Path(REPO_ROOT) / "docker" / name).read_text()
        from_lines = [line for line in text.splitlines() if line.startswith("FROM ")]
        assert from_lines
        assert all("@sha256:" in line for line in from_lines), name
        assert "uv sync --frozen" in text
        assert "DEBIAN_SNAPSHOT=" in text
        assert ":latest" not in text
    grader = (REPO_ROOT / "docker" / "grader.Dockerfile").read_text()
    assert "claude" not in grader.lower().replace("no claude code", "")
    assert "frontiercad/tools" not in grader
    assert "frontiercad/harness" not in grader
    sandbox = (REPO_ROOT / "docker" / "sandbox.Dockerfile").read_text()
    assert "USER sandbox" in sandbox
    assert "frontiercad/verifiers" not in sandbox
    assert "hidden" not in sandbox
    assert "calculix-ccx" not in sandbox and "calculix-ccx" in grader
