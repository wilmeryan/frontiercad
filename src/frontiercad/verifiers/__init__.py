"""Verifiers and the grader.

This package root only exports the dependency-light pieces (result models, the
abstract base, the digest). The concrete verifiers need the geometry kernel and are
reached through :func:`frontiercad.verifiers.registry.default_registry`.
"""

from frontiercad.verifiers.base import (
    CandidateError,
    CheckResult,
    GradeReport,
    Verifier,
    VerifierRegistry,
)
from frontiercad.verifiers.digest import scorer_digest, scorer_source_files

__all__ = [
    "CandidateError",
    "CheckResult",
    "GradeReport",
    "Verifier",
    "VerifierRegistry",
    "scorer_digest",
    "scorer_source_files",
]
