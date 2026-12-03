"""Task sources: where tasks come from.

The on-disk layout is private to this module. The rest of the code base only uses
the :class:`TaskSource` interface, so another packaging format can be added by
writing one more subclass.

Layout handled here, one directory per task::

    <task-id>/
        task.json        the Task model
        inputs/          files copied into the sandbox
        hidden/          grader.json + reference solution; never enters the sandbox

A *bundle* is a directory or tarball of task directories plus a ``bundle.json``
whose checksum covers every other file.
"""

from __future__ import annotations

import hashlib
import tarfile
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from frontiercad.tasks.models import BundleManifest, GraderConfig, Task

TASK_FILE = "task.json"
INPUTS_DIR = "inputs"
HIDDEN_DIR = "hidden"
GRADER_FILE = "grader.json"
BUNDLE_FILE = "bundle.json"
TARBALL_SUFFIXES = (".tar", ".tar.gz", ".tgz")


class TaskSourceError(Exception):
    """A task source is malformed or a task could not be loaded."""


class BundleError(TaskSourceError):
    """A bundle is missing its manifest or fails checksum verification."""


def tree_checksum(root: Path, exclude: frozenset[str] = frozenset({BUNDLE_FILE})) -> str:
    """SHA-256 over every file under ``root``, in sorted relative-path order.

    Each file contributes its POSIX relative path and the SHA-256 of its bytes, so
    renames, additions and removals all change the result. Top-level names in
    ``exclude`` are skipped (the manifest cannot contain its own checksum).
    """
    digest = hashlib.sha256()
    files = sorted(
        (p.relative_to(root).as_posix(), p)
        for p in root.rglob("*")
        if p.is_file() and p.relative_to(root).as_posix() not in exclude
    )
    for relative, path in files:
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).hexdigest().encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


class TaskSource(ABC):
    """A named, checksummed collection of tasks."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Name of the collection (the bundle name for bundles)."""

    @property
    @abstractmethod
    def checksum(self) -> str:
        """SHA-256 identifying the exact contents of the collection."""

    @abstractmethod
    def task_ids(self) -> tuple[str, ...]:
        """Ids of every task, sorted."""

    @abstractmethod
    def load_task(self, task_id: str) -> Task:
        """The agent-visible task definition."""

    @abstractmethod
    def grader_config(self, task_id: str) -> GraderConfig:
        """The hidden grader configuration."""

    @abstractmethod
    def inputs(self, task_id: str) -> AbstractContextManager[Path]:
        """A directory holding exactly the task's input files, for copying into a sandbox."""

    @abstractmethod
    def hidden(self, task_id: str) -> AbstractContextManager[Path]:
        """The directory of hidden grading files. Must never be given to a sandbox."""

    def tasks(self) -> tuple[Task, ...]:
        return tuple(self.load_task(task_id) for task_id in self.task_ids())


class DirectorySource(TaskSource):
    """A plain directory of task directories. No manifest is required."""

    def __init__(self, root: Path) -> None:
        if not root.is_dir():
            raise TaskSourceError(f"task directory not found: {root}")
        self._root = root
        self._checksum: str | None = None

    @property
    def root(self) -> Path:
        return self._root

    @property
    def name(self) -> str:
        return self._root.resolve().name

    @property
    def checksum(self) -> str:
        if self._checksum is None:
            self._checksum = tree_checksum(self._root)
        return self._checksum

    def task_ids(self) -> tuple[str, ...]:
        return tuple(
            sorted(p.name for p in self._root.iterdir() if p.is_dir() and (p / TASK_FILE).is_file())
        )

    def load_task(self, task_id: str) -> Task:
        task_file = self._task_dir(task_id) / TASK_FILE
        try:
            task = Task.model_validate_json(task_file.read_bytes())
        except (OSError, ValidationError) as exc:
            raise TaskSourceError(f"cannot load task {task_id!r}: {exc}") from exc
        if task.id != task_id:
            raise TaskSourceError(f"task directory {task_id!r} holds a task with id {task.id!r}")
        present = self._file_names(self._task_dir(task_id) / INPUTS_DIR)
        if present != set(task.input_files):
            raise TaskSourceError(
                f"task {task_id!r}: inputs/ holds {sorted(present)} "
                f"but task.json lists {sorted(task.input_files)}"
            )
        return task

    def grader_config(self, task_id: str) -> GraderConfig:
        grader_file = self._task_dir(task_id) / HIDDEN_DIR / GRADER_FILE
        try:
            return GraderConfig.model_validate_json(grader_file.read_bytes())
        except (OSError, ValidationError) as exc:
            raise TaskSourceError(f"cannot load grader config for {task_id!r}: {exc}") from exc

    @contextmanager
    def inputs(self, task_id: str) -> Generator[Path]:
        self.load_task(task_id)
        directory = self._task_dir(task_id) / INPUTS_DIR
        if directory.is_dir():
            yield directory
        else:
            with tempfile.TemporaryDirectory(prefix="frontiercad-inputs-") as empty:
                yield Path(empty)

    @contextmanager
    def hidden(self, task_id: str) -> Generator[Path]:
        directory = self._task_dir(task_id) / HIDDEN_DIR
        if not directory.is_dir():
            raise TaskSourceError(f"task {task_id!r} has no hidden/ directory")
        yield directory

    def _task_dir(self, task_id: str) -> Path:
        directory = self._root / task_id
        if Path(task_id).name != task_id or not (directory / TASK_FILE).is_file():
            raise TaskSourceError(f"unknown task: {task_id!r}")
        return directory

    @staticmethod
    def _file_names(directory: Path) -> set[str]:
        if not directory.is_dir():
            return set()
        return {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}


class BundleSource(TaskSource):
    """A task bundle: a directory or tarball with a ``bundle.json`` manifest.

    The checksum in the manifest is verified against the contents before any task
    can be loaded; construction fails with :class:`BundleError` on a mismatch.
    """

    def __init__(self, path: Path) -> None:
        self._extracted: tempfile.TemporaryDirectory[str] | None = None
        if path.is_dir():
            root = path
        elif path.is_file() and path.name.endswith(TARBALL_SUFFIXES):
            self._extracted = tempfile.TemporaryDirectory(prefix="frontiercad-bundle-")
            root = Path(self._extracted.name)
            try:
                with tarfile.open(path) as archive:
                    archive.extractall(root, filter="data")
            except (tarfile.TarError, OSError) as exc:
                raise BundleError(f"cannot extract bundle {path}: {exc}") from exc
        else:
            raise BundleError(f"not a bundle directory or tarball: {path}")

        manifest_file = root / BUNDLE_FILE
        if not manifest_file.is_file():
            raise BundleError(f"{path} has no {BUNDLE_FILE}")
        try:
            self._manifest = BundleManifest.model_validate_json(manifest_file.read_bytes())
        except ValidationError as exc:
            raise BundleError(f"invalid {BUNDLE_FILE} in {path}: {exc}") from exc

        actual = tree_checksum(root)
        if actual != self._manifest.checksum:
            raise BundleError(
                f"bundle {self._manifest.name!r} failed checksum verification: "
                f"manifest says {self._manifest.checksum}, contents hash to {actual}"
            )
        self._directory = DirectorySource(root)

    @staticmethod
    def is_bundle(path: Path) -> bool:
        if path.is_dir():
            return (path / BUNDLE_FILE).is_file()
        return path.is_file() and path.name.endswith(TARBALL_SUFFIXES)

    @staticmethod
    def pack(directory: Path, tarball: Path) -> None:
        """Write a bundle directory as a tarball with a stable member order and metadata."""
        mode: Literal["w:gz", "w"] = "w:gz" if tarball.name.endswith(("gz", "tgz")) else "w"
        with tarfile.open(tarball, mode) as out:
            for path in sorted(p for p in directory.rglob("*") if p.is_file()):
                info = tarfile.TarInfo(path.relative_to(directory).as_posix())
                info.size = path.stat().st_size
                info.mode = 0o644
                with path.open("rb") as handle:
                    out.addfile(info, handle)

    @property
    def manifest(self) -> BundleManifest:
        return self._manifest

    @property
    def name(self) -> str:
        return self._manifest.name

    @property
    def checksum(self) -> str:
        return self._manifest.checksum

    def task_ids(self) -> tuple[str, ...]:
        return self._directory.task_ids()

    def load_task(self, task_id: str) -> Task:
        return self._directory.load_task(task_id)

    def grader_config(self, task_id: str) -> GraderConfig:
        return self._directory.grader_config(task_id)

    def inputs(self, task_id: str) -> AbstractContextManager[Path]:
        return self._directory.inputs(task_id)

    def hidden(self, task_id: str) -> AbstractContextManager[Path]:
        return self._directory.hidden(task_id)


def open_source(path: Path) -> TaskSource:
    """Open ``path`` as a bundle if it is one, otherwise as a plain task directory."""
    if BundleSource.is_bundle(path):
        return BundleSource(path)
    return DirectorySource(path)
