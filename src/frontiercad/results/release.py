"""Release files: what a benchmark version pins."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from frontiercad.harness.prompt import StandardPrompt
from frontiercad.runner.records import Limits
from frontiercad.tasks.sources import TaskSourceError, open_source
from frontiercad.verifiers.digest import scorer_digest

SHA256 = r"^[0-9a-f]{64}$"


class ReleaseBundle(BaseModel):
    """A task bundle covered by a release. ``path`` is set for bundles that ship in
    this repository (relative to the repository root)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    checksum: str = Field(pattern=SHA256)
    path: str | None = None


class Release(BaseModel):
    """``releases/<version>.json``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    limits: Limits
    standard_prompt_sha256: str = Field(pattern=SHA256)
    scorer_digest: str = Field(pattern=SHA256)
    bundles: tuple[ReleaseBundle, ...] = Field(min_length=1)


def load_release(releases_dir: Path, version: str) -> Release:
    """Read ``<releases_dir>/<version>.json``."""
    path = releases_dir / f"{version}.json"
    if not path.is_file():
        raise FileNotFoundError(f"no release file for version {version}: {path}")
    try:
        return Release.model_validate_json(path.read_bytes())
    except ValidationError as exc:
        raise ValueError(f"invalid release file {path}: {exc}") from exc


class ReleaseChecker:
    """Recomputes what a release pins and reports every difference."""

    def __init__(self, repository_root: Path) -> None:
        self._root = repository_root

    def check(self, release: Release, version: str) -> list[str]:
        """Problems found; an empty list means the release matches this checkout."""
        problems: list[str] = []
        if release.version != version:
            problems.append(f"file is for version {release.version}, expected {version}")
        digest = scorer_digest()
        if digest != release.scorer_digest:
            problems.append(
                f"scorer digest differs: release {release.scorer_digest}, recomputed {digest}"
            )
        prompt = StandardPrompt.sha256()
        if prompt != release.standard_prompt_sha256:
            problems.append(
                "standard harness prompt hash differs: "
                f"release {release.standard_prompt_sha256}, recomputed {prompt}"
            )
        for bundle in release.bundles:
            if bundle.path is None:
                continue
            problems.extend(self._check_bundle(release, bundle, self._root / bundle.path))
        return problems

    @staticmethod
    def _check_bundle(release: Release, bundle: ReleaseBundle, path: Path) -> list[str]:
        try:
            source = open_source(path)
            tasks = source.tasks()
        except TaskSourceError as exc:
            return [f"bundle {bundle.name!r}: {exc}"]
        problems: list[str] = []
        if source.name != bundle.name:
            problems.append(
                f"bundle at {path} is named {source.name!r}, release says {bundle.name!r}"
            )
        if source.checksum != bundle.checksum:
            problems.append(
                f"bundle {bundle.name!r} checksum differs: "
                f"release {bundle.checksum}, actual {source.checksum}"
            )
        for task in tasks:
            if (task.max_turns, task.max_output_tokens) != (
                release.limits.max_turns,
                release.limits.max_output_tokens,
            ):
                problems.append(
                    f"task {task.id!r} in bundle {bundle.name!r} does not use the release limits"
                )
        return problems
