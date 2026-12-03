"""The built-in verifiers."""

from __future__ import annotations

import importlib
import os

from frontiercad.verifiers.assembly import SolidsDoNotOverlap
from frontiercad.verifiers.base import VerifierRegistry
from frontiercad.verifiers.bounding_box import BoundingBoxWithin
from frontiercad.verifiers.face_types import FaceTypeCounts
from frontiercad.verifiers.holes import HoleAxesAligned
from frontiercad.verifiers.interference import NoInterference
from frontiercad.verifiers.loads import CarriesLoads
from frontiercad.verifiers.mass import MassBelow
from frontiercad.verifiers.material import MaterialPresent
from frontiercad.verifiers.pipes import PipeRoutes
from frontiercad.verifiers.sweep import MechanismSweep, RotationSweep
from frontiercad.verifiers.valid_solid import ValidSolid
from frontiercad.verifiers.volume import VolumeWithin

# Comma-separated modules, each with a ``VERIFIERS`` list, that the grader loads on top of
# the built-in verifiers. A task set whose checks are not published sets this in its own
# grader image; the sandbox image never does.
EXTRA_MODULES_ENV = "FRONTIERCAD_VERIFIER_MODULES"


def default_registry() -> VerifierRegistry:
    """A registry holding every verifier that ships with the benchmark, and those of
    the modules named in ``FRONTIERCAD_VERIFIER_MODULES``."""
    registry = VerifierRegistry(
        [
            ValidSolid(),
            BoundingBoxWithin(),
            VolumeWithin(),
            MassBelow(),
            NoInterference(),
            MaterialPresent(),
            RotationSweep(),
            MechanismSweep(),
            SolidsDoNotOverlap(),
            PipeRoutes(),
            HoleAxesAligned(),
            FaceTypeCounts(),
            CarriesLoads(),
        ]
    )
    for module in filter(
        None, (m.strip() for m in os.environ.get(EXTRA_MODULES_ENV, "").split(","))
    ):
        for verifier in importlib.import_module(module).VERIFIERS:
            registry.register(verifier)
    return registry
