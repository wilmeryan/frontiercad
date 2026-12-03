"""The verifier extension point and the result models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, JsonValue

if TYPE_CHECKING:
    from frontiercad.geometry import SolidModel


class CandidateError(Exception):
    """The candidate deliverable itself is unusable (for example, not a readable STEP file).

    The grader reports this as a failed check. Any other exception raised by a
    verifier is a verifier error and is never counted against the attempt.
    """


class CheckResult(BaseModel):
    """The outcome of one check."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    passed: bool
    measured: JsonValue = None
    expected: JsonValue = None
    details: str = ""


class GradeReport(BaseModel):
    """Everything the grader produced for one candidate.

    ``score`` is 1.0 when every hard gate passed and 0.0 when one failed. It is
    ``None`` when a hard gate could not be evaluated because its verifier raised;
    ``verifier_errors`` names every check whose verifier raised.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    results: tuple[CheckResult, ...]
    score: float | None
    verifier_errors: tuple[str, ...] = ()
    scorer_digest: str


class Verifier(ABC):
    """One kind of programmatic check on a candidate STEP file."""

    @property
    @abstractmethod
    def name(self) -> str:
        """The name grader configs use to select this verifier."""

    @abstractmethod
    def run(
        self,
        candidate_step_path: Path,
        hidden_dir: Path,
        params: Mapping[str, JsonValue],
    ) -> CheckResult:
        """Check the candidate. Raise :class:`CandidateError` if it cannot be read."""

    def load_candidate(self, candidate_step_path: Path) -> SolidModel:
        """Read the candidate STEP file, mapping read failures to :class:`CandidateError`."""
        from frontiercad.geometry import SolidModel, StepLoadError

        try:
            return SolidModel.from_step(candidate_step_path)
        except StepLoadError as exc:
            raise CandidateError(str(exc)) from exc


class VerifierRegistry:
    """Looks verifiers up by name."""

    def __init__(self, verifiers: Iterable[Verifier] = ()) -> None:
        self._verifiers: dict[str, Verifier] = {}
        for verifier in verifiers:
            self.register(verifier)

    def register(self, verifier: Verifier) -> None:
        if verifier.name in self._verifiers:
            raise ValueError(f"verifier {verifier.name!r} is already registered")
        self._verifiers[verifier.name] = verifier

    def get(self, name: str) -> Verifier:
        try:
            return self._verifiers[name]
        except KeyError:
            raise KeyError(f"unknown verifier: {name!r}") from None

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._verifiers))
