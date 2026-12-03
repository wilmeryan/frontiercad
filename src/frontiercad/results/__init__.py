"""Scoring deliverables, the result-file schema, releases and validation."""

from frontiercad.results.grading import (
    DockerGradingBackend,
    GradingBackend,
    GradingError,
    InProcessGradingBackend,
    ModalGradingBackend,
)
from frontiercad.results.release import Release, ReleaseBundle, ReleaseChecker, load_release
from frontiercad.results.schema import (
    AttemptResult,
    AttemptStatus,
    ResultFile,
    TaskResult,
    pass_at_1,
    pass_at_n,
)
from frontiercad.results.scorer import RunInfo, Scorer, ScoringError
from frontiercad.results.validation import ResultValidator

__all__ = [
    "AttemptResult",
    "AttemptStatus",
    "DockerGradingBackend",
    "GradingBackend",
    "GradingError",
    "InProcessGradingBackend",
    "ModalGradingBackend",
    "Release",
    "ReleaseBundle",
    "ReleaseChecker",
    "ResultFile",
    "ResultValidator",
    "RunInfo",
    "Scorer",
    "ScoringError",
    "TaskResult",
    "load_release",
    "pass_at_1",
    "pass_at_n",
]
