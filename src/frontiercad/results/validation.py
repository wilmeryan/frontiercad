"""Validation of a result file against a release."""

from __future__ import annotations

from frontiercad.results.release import Release
from frontiercad.results.schema import ResultFile


class ResultValidator:
    """Checks that a (schema-valid) result file was produced under a given release."""

    def __init__(self, release: Release) -> None:
        self._release = release

    def validate(self, result: ResultFile) -> list[str]:
        """Problems found; an empty list means the result is valid for the release."""
        release = self._release
        problems: list[str] = []
        if result.benchmark_version != release.version:
            problems.append(
                f"benchmark version {result.benchmark_version} is not release {release.version}"
            )
        if result.scorer_digest != release.scorer_digest:
            problems.append(
                "scorer digest does not match the release: the deliverables were scored "
                "with different verifier code"
            )
        bundles = {bundle.name: bundle.checksum for bundle in release.bundles}
        if result.bundle_name not in bundles:
            problems.append(
                f"bundle {result.bundle_name!r} is not part of release {release.version}"
            )
        elif bundles[result.bundle_name] != result.bundle_checksum:
            problems.append(f"bundle {result.bundle_name!r} checksum does not match the release")
        if result.limits != release.limits:
            problems.append(
                f"limits {result.limits.model_dump()} differ from the release limits "
                f"{release.limits.model_dump()}"
            )
        errors = result.verifier_error_count()
        if errors:
            problems.append(
                f"{errors} attempt(s) have verifier errors; fix the grading set-up and score again"
            )
        return problems
