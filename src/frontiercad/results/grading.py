"""Where grading runs."""

from __future__ import annotations

import contextlib
import io
import tarfile
from abc import ABC, abstractmethod
from pathlib import Path

import docker
import docker.errors
from pydantic import ValidationError

from frontiercad.sandbox.base import IMAGE_PYTHON
from frontiercad.sandbox.modal_backend import DEFAULT_MODAL_APP, drop_privileges, modal_image
from frontiercad.tasks.models import GraderConfig
from frontiercad.verifiers.base import GradeReport
from frontiercad.verifiers.digest import scorer_digest

DEFAULT_GRADER_IMAGE = "frontiercad-grader:0.1.0"
DEFAULT_GRADER_DOCKERFILE = "docker/grader.Dockerfile"
GRADING_DIR = "/grading"
GRADING_TIMEOUT_S = 1800


class GradingError(Exception):
    """Grading could not be carried out (as opposed to a candidate failing a check)."""


class GradingBackend(ABC):
    """Grades one candidate STEP file against a grader config."""

    @abstractmethod
    def grade(self, config: GraderConfig, candidate: Path, hidden_dir: Path) -> GradeReport:
        """Run every check of ``config`` on ``candidate``."""


class InProcessGradingBackend(GradingBackend):
    """Grades in the current interpreter. Needs the geometry kernel installed.

    This is what runs inside the grader image; it is also handy for developing
    verifiers. Published results must come from :class:`DockerGradingBackend`.
    """

    def grade(self, config: GraderConfig, candidate: Path, hidden_dir: Path) -> GradeReport:
        from frontiercad.verifiers.grader import Grader

        return Grader().grade(config, candidate, hidden_dir)


def _parse_report(stdout: str, stderr: str, image: str) -> GradeReport:
    """Read the grader's report and refuse one produced by different scorer code."""
    lines = stdout.strip().splitlines()
    try:
        report = GradeReport.model_validate_json(lines[-1] if lines else "")
    except ValidationError as exc:
        raise GradingError(f"grader produced no report: {stderr[-2000:]}") from exc
    if report.scorer_digest != scorer_digest():
        raise GradingError(
            f"grader image {image!r} was built from different scorer sources "
            f"(image {report.scorer_digest[:12]}, local {scorer_digest()[:12]}); rebuild it"
        )
    return report


def _grading_files(config: GraderConfig, candidate: Path, hidden_dir: Path) -> dict[str, bytes]:
    """What the grader reads, keyed by path below ``GRADING_DIR``."""
    files = {
        "config.json": config.model_dump_json().encode("utf-8"),
        "candidate.step": candidate.read_bytes(),
    }
    for path in sorted(p for p in hidden_dir.rglob("*") if p.is_file()):
        files[f"hidden/{path.relative_to(hidden_dir).as_posix()}"] = path.read_bytes()
    return files


def _grader_command() -> list[str]:
    return [
        "timeout",
        "--signal=KILL",
        str(GRADING_TIMEOUT_S),
        IMAGE_PYTHON,
        "-m",
        "frontiercad.verifiers",
        "--config",
        f"{GRADING_DIR}/config.json",
        "--candidate",
        f"{GRADING_DIR}/candidate.step",
        "--hidden",
        f"{GRADING_DIR}/hidden",
    ]


class ModalGradingBackend(GradingBackend):
    """Grades inside a fresh Modal sandbox of the grader image with the network blocked.

    The same contract as :class:`DockerGradingBackend`: inputs are copied in, the
    grader runs as an unprivileged user, the sandbox is destroyed afterwards, and
    the report must carry the caller's scorer digest.
    """

    GRADER_UID = 1000

    def __init__(
        self,
        image: str = DEFAULT_GRADER_DOCKERFILE,
        app_name: str = DEFAULT_MODAL_APP,
        memory_bytes: int = 2 * 1024**3,
        cpus: float = 2.0,
    ) -> None:
        self._image = image
        self._app_name = app_name
        self._memory_bytes = memory_bytes
        self._cpus = cpus

    def grade(self, config: GraderConfig, candidate: Path, hidden_dir: Path) -> GradeReport:
        import modal
        import modal.exception

        files = _grading_files(config, candidate, hidden_dir)
        try:
            app = modal.App.lookup(self._app_name, create_if_missing=True)
            sandbox = modal.Sandbox.create(
                "sleep",
                str(GRADING_TIMEOUT_S + 120),
                app=app,
                image=modal_image(self._image),
                timeout=GRADING_TIMEOUT_S + 180,
                cpu=self._cpus,
                memory=self._memory_bytes // 1024**2,
                block_network=True,
            )
            try:
                for name, data in files.items():
                    target = f"{GRADING_DIR}/{name}"
                    sandbox.filesystem.make_directory(target.rsplit("/", 1)[0], create_parents=True)
                    sandbox.filesystem.write_bytes(data, target)
                process = sandbox.exec(
                    *drop_privileges("grader", self.GRADER_UID, _grader_command()),
                    timeout=GRADING_TIMEOUT_S + 60,
                )
                stdout = process.stdout.read()
                stderr = process.stderr.read()
                process.wait()
            finally:
                sandbox.terminate()
        except modal.exception.Error as exc:
            raise GradingError(f"Modal grader sandbox failed: {exc}") from exc
        return _parse_report(stdout, stderr, self._image)


class DockerGradingBackend(GradingBackend):
    """Grades inside a fresh grader-image container with no network.

    The candidate, grader config and hidden files are copied into the container
    (nothing is mounted), the grader runs as an unprivileged user, and the container
    is removed afterwards. The report must carry the same scorer digest as the
    calling code, which catches a stale image.
    """

    def __init__(
        self,
        image: str = DEFAULT_GRADER_IMAGE,
        memory_bytes: int = 2 * 1024**3,
        cpus: float = 2.0,
    ) -> None:
        self._image = image
        self._memory_bytes = memory_bytes
        self._cpus = cpus

    def grade(self, config: GraderConfig, candidate: Path, hidden_dir: Path) -> GradeReport:
        archive = self._archive(_grading_files(config, candidate, hidden_dir))
        try:
            client = docker.from_env()
        except docker.errors.DockerException as exc:
            raise GradingError(f"cannot reach the Docker daemon: {exc}") from exc
        try:
            try:
                container = client.containers.create(
                    self._image,
                    command=_grader_command(),
                    network_mode="none",
                    mem_limit=self._memory_bytes,
                    memswap_limit=self._memory_bytes,
                    nano_cpus=int(self._cpus * 1e9),
                    pids_limit=256,
                    cap_drop=["ALL"],
                    security_opt=["no-new-privileges"],
                )
            except docker.errors.ImageNotFound as exc:
                raise GradingError(
                    f"grader image {self._image!r} not found; build it with `make images`"
                ) from exc
            try:
                container.put_archive(GRADING_DIR, archive)
                container.start()
                container.wait(timeout=GRADING_TIMEOUT_S + 30)
                stdout = container.logs(stdout=True, stderr=False).decode("utf-8", "replace")
                stderr = container.logs(stdout=False, stderr=True).decode("utf-8", "replace")
            finally:
                with contextlib.suppress(docker.errors.DockerException):
                    container.remove(force=True, v=True)
        except docker.errors.DockerException as exc:
            raise GradingError(f"grader container failed: {exc}") from exc
        finally:
            with contextlib.suppress(docker.errors.DockerException):
                client.close()

        return _parse_report(stdout, stderr, self._image)

    @staticmethod
    def _archive(files: dict[str, bytes]) -> bytes:
        """A tar of the grading files for the container."""
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            for name, data in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                info.mode = 0o644
                archive.addfile(info, io.BytesIO(data))
        return buffer.getvalue()
