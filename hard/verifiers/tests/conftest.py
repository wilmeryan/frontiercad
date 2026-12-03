"""Tests of the hard tasks' checks: ``uv run pytest hard/verifiers/tests`` from the repository root."""

import sys
from collections.abc import Callable
from pathlib import Path

import cadquery as cq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ShapeWriter = Callable[[cq.Workplane, str], Path]


@pytest.fixture
def write_step(tmp_path: Path) -> ShapeWriter:
    def write(shape: cq.Workplane, name: str) -> Path:
        path = tmp_path / name
        cq.exporters.export(shape, str(path))
        return path

    return write
