"""The scorer digest: a fingerprint of the code that decides scores."""

from __future__ import annotations

import hashlib
from pathlib import Path

# Sub-packages whose sources decide a score: the verifiers and grader, and the
# geometry kernel they measure with.
SCORER_PACKAGES: tuple[str, ...] = ("geometry", "verifiers")


def scorer_source_files(package_root: Path | None = None) -> tuple[Path, ...]:
    """The scorer source files in their fixed order (sorted POSIX relative path)."""
    root = package_root if package_root is not None else Path(__file__).resolve().parent.parent
    files = [p for package in SCORER_PACKAGES for p in (root / package).glob("*.py")]
    return tuple(sorted(files, key=lambda p: p.relative_to(root).as_posix()))


def scorer_digest(package_root: Path | None = None) -> str:
    """SHA-256 over the scorer source files, each prefixed by its relative path."""
    root = package_root if package_root is not None else Path(__file__).resolve().parent.parent
    digest = hashlib.sha256()
    for path in scorer_source_files(root):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
        digest.update(b"\0")
    return digest.hexdigest()
