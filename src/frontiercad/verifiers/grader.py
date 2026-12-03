"""The grader: runs a grader config against one candidate STEP file."""

from __future__ import annotations

from pathlib import Path

from frontiercad.tasks.models import CheckSpec, GraderConfig
from frontiercad.verifiers.base import CandidateError, CheckResult, GradeReport, VerifierRegistry
from frontiercad.verifiers.digest import scorer_digest
from frontiercad.verifiers.registry import default_registry

SKIPPED = "skipped: an earlier hard gate did not pass"
VERIFIER_ERROR_PREFIX = "verifier error: "


class Grader:
    """Runs hard gates in order with short-circuit, then the soft checks.

    Every check in the config gets a :class:`CheckResult`, including hard gates that
    were skipped after an earlier one failed. The score is 1.0 only if every hard
    gate passed. A verifier that raises is recorded as a verifier error: it is never
    a failed attempt, and if it hits a hard gate the score is ``None``.
    """

    def __init__(self, registry: VerifierRegistry | None = None) -> None:
        self._registry = registry if registry is not None else default_registry()

    def grade(
        self, config: GraderConfig, candidate_step_path: Path, hidden_dir: Path
    ) -> GradeReport:
        outcomes: dict[str, CheckResult] = {}
        errors: list[str] = []
        gates_passed = True
        gate_errored = False

        for spec in config.hard_gates:
            if not gates_passed:
                outcomes[spec.name] = CheckResult(name=spec.name, passed=False, details=SKIPPED)
                continue
            result, errored = self._run_check(spec, candidate_step_path, hidden_dir)
            outcomes[spec.name] = result
            if errored:
                errors.append(spec.name)
                gate_errored = True
            gates_passed = result.passed

        for spec in config.soft_checks:
            result, errored = self._run_check(spec, candidate_step_path, hidden_dir)
            outcomes[spec.name] = result
            if errored:
                errors.append(spec.name)

        score = None if gate_errored else (1.0 if gates_passed else 0.0)
        return GradeReport(
            results=tuple(outcomes[spec.name] for spec in config.checks),
            score=score,
            verifier_errors=tuple(errors),
            scorer_digest=scorer_digest(),
        )

    def _run_check(
        self, spec: CheckSpec, candidate_step_path: Path, hidden_dir: Path
    ) -> tuple[CheckResult, bool]:
        """Run one check. Returns ``(result, verifier_errored)``."""
        try:
            verifier = self._registry.get(spec.verifier)
            result = verifier.run(candidate_step_path, hidden_dir, spec.params)
        except CandidateError as exc:
            return CheckResult(name=spec.name, passed=False, details=str(exc)), False
        except Exception as exc:
            details = f"{VERIFIER_ERROR_PREFIX}{type(exc).__name__}: {exc}"
            return CheckResult(name=spec.name, passed=False, details=details), True
        return result.model_copy(update={"name": spec.name}), False
