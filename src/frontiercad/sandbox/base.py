"""The sandbox extension point."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from frontiercad.tasks.models import Task
from frontiercad.tools.base import DELIVERABLE_NAME, PROGRAM_NAME

WORKSPACE = "/workspace"
OUTPUT_DIR = "/workspace/out"
DELIVERABLE_PATH = f"{OUTPUT_DIR}/{DELIVERABLE_NAME}"
PROGRAM_PATH = f"{OUTPUT_DIR}/{PROGRAM_NAME}"
AGENT_WORKDIR = "/home/agent/work"
# The interpreter holding the locked dependencies inside both images. It is addressed by
# path: the images leave the system `python` first on PATH, because hosted platforms
# (Modal) install their own runtime into whatever `python` resolves to.
IMAGE_PYTHON = "/opt/venv/bin/python"
TOOL_SERVER_COMMAND = (IMAGE_PYTHON, "-m", "frontiercad.tools.server")
TOOL_CLIENT_COMMAND = (IMAGE_PYTHON, "-m", "frontiercad.tools.client")
# Exit status of a command ended by `timeout --signal=KILL`.
KILLED_BY_TIMEOUT = 137


class SandboxError(Exception):
    """The sandbox could not be created or an operation on it failed."""


class SandboxTimeoutError(SandboxError):
    """The sandbox's wall-clock limit has been used up."""


class ExecUser(StrEnum):
    """The unprivileged users of a sandbox.

    ``TOOLS`` owns the workspace and runs the tool server and the agent's code.
    ``AGENT`` runs an in-sandbox agent process and is the only user that is ever
    handed a credential, so code executed by the tools cannot read it.
    """

    TOOLS = "sandbox"
    AGENT = "agent"


# Fixed by the sandbox image (docker/sandbox.Dockerfile).
USER_IDS: dict[ExecUser, int] = {ExecUser.TOOLS: 1000, ExecUser.AGENT: 1001}


def files_to_copy(source: Path) -> list[tuple[Path, str]]:
    """The files ``copy_in(source, ...)`` sends, each with its path below the destination."""
    if source.is_dir():
        files = sorted(p for p in source.rglob("*") if p.is_file())
        return [(p, p.relative_to(source).as_posix()) for p in files]
    if source.is_file():
        return [(source, source.name)]
    raise SandboxError(f"nothing to copy in at {source}")


class ResourceLimits(BaseModel):
    """Per-sandbox resource limits."""

    model_config = ConfigDict(frozen=True)

    cpus: float = Field(default=2.0, gt=0.0)
    memory_bytes: int = Field(default=2 * 1024**3, gt=0)
    wall_clock_s: int = Field(default=1800, gt=0)
    pids: int = Field(default=512, gt=0)


class ExecResult(BaseModel):
    """What a command run in the sandbox produced."""

    model_config = ConfigDict(frozen=True)

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False


class SandboxBackend(ABC):
    """Creates one sandbox at a time: fresh for each rollout, destroyed afterwards."""

    @abstractmethod
    def start(self, task: Task) -> None:
        """Create a fresh sandbox for ``task`` exposing the task's allowed tools."""

    @abstractmethod
    def exec(
        self,
        command: Sequence[str],
        *,
        user: ExecUser = ExecUser.TOOLS,
        env: Mapping[str, str] | None = None,
        workdir: str | None = None,
        timeout_s: float | None = None,
    ) -> ExecResult:
        """Run a command to completion inside the sandbox.

        ``env`` is given to this one process only. It is the only way a credential
        may enter a sandbox.
        """

    @abstractmethod
    def copy_in(self, source: Path, destination: str) -> None:
        """Copy a host file, or the contents of a host directory, into a sandbox directory."""

    @abstractmethod
    def copy_out(self, source: str, destination: Path) -> None:
        """Copy one file out of the sandbox to the host path ``destination``."""

    @abstractmethod
    def stop(self) -> None:
        """Destroy the sandbox. Safe to call when none is running."""

    @contextmanager
    def session(self, task: Task) -> Generator[SandboxBackend]:
        """Start a sandbox for ``task`` and guarantee it is destroyed."""
        try:
            self.start(task)
            yield self
        finally:
            self.stop()
