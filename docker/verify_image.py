"""Image self-test, run inside a built image:

    docker run --rm IMAGE /opt/venv/bin/python /opt/frontiercad/verify_image.py sandbox|grader

(`make verify-images` does this for both images.)

Builds a box in CadQuery, exports it to STEP, reads the STEP back and checks its
volume; then checks that the image holds what its role needs and nothing it must not.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import shutil
import subprocess
import sys
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path

import cadquery as cq

BOX = (10.0, 20.0, 30.0)
EXPECTED_VOLUME = BOX[0] * BOX[1] * BOX[2]


class ImageCheck(ABC):
    """The checks for one image role."""

    @property
    @abstractmethod
    def required_modules(self) -> tuple[str, ...]:
        """Modules that must import."""

    @property
    @abstractmethod
    def forbidden_modules(self) -> tuple[str, ...]:
        """Modules that must not be importable."""

    @abstractmethod
    def check_programs(self) -> list[str]:
        """Check executables; return one line of description per finding."""

    def run(self) -> None:
        self._say(f"python {sys.version.split()[0]}, cadquery {cq.__version__}")
        self._say(f"box round trip: volume {self.box_round_trip():.6f} mm^3")
        for module in self.required_modules:
            loaded = importlib.import_module(module)
            self._say(f"import {module}: {getattr(loaded, '__version__', 'ok')}")
        for module in self.forbidden_modules:
            if self._importable(module):
                raise AssertionError(f"{module} must not be importable in this image")
            self._say(f"absent as required: {module}")
        for line in self.check_programs():
            self._say(line)

    @staticmethod
    def box_round_trip() -> float:
        """Build a box, export STEP, read it back, return the volume read back."""
        box = cq.Workplane("XY").box(*BOX)
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "box.step"
            cq.exporters.export(box, str(path))
            shape = cq.importers.importStep(str(path)).val()
        if not isinstance(shape, cq.Shape):
            raise AssertionError("STEP file did not read back as a shape")
        volume = shape.Volume()
        if abs(volume - EXPECTED_VOLUME) > 1e-6 * EXPECTED_VOLUME:
            raise AssertionError(f"volume {volume} != expected {EXPECTED_VOLUME}")
        return volume

    @staticmethod
    def _importable(module: str) -> bool:
        try:
            return importlib.util.find_spec(module) is not None
        except ModuleNotFoundError:
            return False

    @staticmethod
    def _say(line: str) -> None:
        sys.stdout.write(line + "\n")

    @staticmethod
    def _first_line(command: list[str]) -> str:
        done = subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603
        lines = (done.stdout + done.stderr).strip().splitlines()
        return lines[0].strip() if lines else ""


class SandboxImageCheck(ImageCheck):
    @property
    def required_modules(self) -> tuple[str, ...]:
        return ("trimesh", "numpy", "scipy", "fastmcp", "frontiercad.tools.server")

    @property
    def forbidden_modules(self) -> tuple[str, ...]:
        # No mesher either: the solver is reached through the metered analyse tool only.
        return ("frontiercad.verifiers", "frontiercad.tasks", "gmsh")

    def check_programs(self) -> list[str]:
        if shutil.which("claude") is None:
            raise AssertionError("claude is not on PATH")
        if shutil.which("ccx") is not None:
            raise AssertionError("ccx (CalculiX) must not be in the sandbox image")
        return [f"claude: {self._first_line(['claude', '--version'])}", "absent as required: ccx"]


class GraderImageCheck(ImageCheck):
    @property
    def required_modules(self) -> tuple[str, ...]:
        return ("trimesh", "numpy", "scipy", "gmsh", "frontiercad.verifiers.grader")

    @property
    def forbidden_modules(self) -> tuple[str, ...]:
        return (
            "fastmcp",
            "mcp",
            "litellm",
            "anthropic",
            "openai",
            "docker",
            "frontiercad.tools",
            "frontiercad.harness",
            "frontiercad.runner",
        )

    def check_programs(self) -> list[str]:
        for program in ("claude", "node", "npm"):
            if shutil.which(program) is not None:
                raise AssertionError(f"{program} must not be present in the grader image")
        if shutil.which("ccx") is None:
            raise AssertionError("ccx (CalculiX) is not on PATH")
        return [f"ccx: {self._first_line(['ccx', '-v'])}", "absent as required: claude, node, npm"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("sandbox", "grader"))
    role: str = parser.parse_args(argv).role
    check: ImageCheck = SandboxImageCheck() if role == "sandbox" else GraderImageCheck()
    check.run()
    sys.stdout.write(f"{role} image OK\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
