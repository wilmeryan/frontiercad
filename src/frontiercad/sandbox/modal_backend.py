"""A sandbox backend on Modal (https://modal.com).

Needs the ``modal`` extra and Modal credentials (``modal token new``, or the
``MODAL_TOKEN_ID`` / ``MODAL_TOKEN_SECRET`` environment variables).
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from frontiercad.sandbox.base import (
    KILLED_BY_TIMEOUT,
    TOOL_CLIENT_COMMAND,
    TOOL_SERVER_COMMAND,
    USER_IDS,
    ExecResult,
    ExecUser,
    ResourceLimits,
    SandboxBackend,
    SandboxError,
    SandboxTimeoutError,
    files_to_copy,
)
from frontiercad.tasks.models import Task

if TYPE_CHECKING:
    import modal

DEFAULT_MODAL_APP = "frontiercad"
DEFAULT_SANDBOX_DOCKERFILE = "docker/sandbox.Dockerfile"
READY_TIMEOUT_S = 180.0
HTTPS_PORT = 443


def modal_image(reference: str, context_dir: Path | None = None) -> modal.Image:
    """Resolve an image reference for Modal.

    A path to a Dockerfile is built by Modal with ``context_dir`` (default: the
    current directory) as the build context; anything else is pulled as a registry
    reference, which is the reproducible choice once the images are published.
    """
    import modal

    if reference.endswith("Dockerfile") or Path(reference).is_file():
        return modal.Image.from_dockerfile(
            reference, context_dir=context_dir if context_dir is not None else Path.cwd()
        )
    return modal.Image.from_registry(reference)


def drop_privileges(user_name: str, uid: int, command: Sequence[str]) -> list[str]:
    """Wrap ``command`` so that it runs as an unprivileged user that cannot regain root.

    Modal starts every process in a sandbox as root and ignores the image's USER, so
    the backend has to step down itself.
    """
    return [
        "env",
        f"HOME=/home/{user_name}",
        f"USER={user_name}",
        "setpriv",
        f"--reuid={uid}",
        f"--regid={uid}",
        "--init-groups",
        "--no-new-privs",
        "--",
        *command,
    ]


def allowlist_domains(egress_allowlist: Sequence[str]) -> list[str]:
    """Turn ``host:443`` destinations into the host names Modal's allowlist takes."""
    domains: list[str] = []
    for destination in egress_allowlist:
        host, _, port = destination.rpartition(":")
        if not host or int(port) != HTTPS_PORT:
            raise SandboxError(
                f"Modal's domain allowlist only covers TLS on port 443, got {destination!r}"
            )
        domains.append(host)
    return domains


class ModalBackend(SandboxBackend):
    """Runs each sandbox as a Modal Sandbox with CPU, memory and wall-clock limits.

    Network policy uses Modal's own controls: with an empty ``egress_allowlist`` the
    sandbox is created with ``block_network=True``; otherwise outbound traffic is
    limited to TLS connections to the allowlisted host names
    (``outbound_domain_allowlist``).

    A credential passed through ``exec(env=...)`` reaches that one process, which
    runs as the agent user; the tool server and the agent's code run as a different
    user and cannot read it. It does pass through Modal's API to get there.
    """

    def __init__(
        self,
        image: str = DEFAULT_SANDBOX_DOCKERFILE,
        limits: ResourceLimits | None = None,
        egress_allowlist: Sequence[str] = (),
        app_name: str = DEFAULT_MODAL_APP,
    ) -> None:
        self._image = image
        self._limits = limits if limits is not None else ResourceLimits()
        self._domains = allowlist_domains(egress_allowlist)
        self._app_name = app_name
        self._sandbox: modal.Sandbox | None = None
        self._deadline = 0.0

    @property
    def sandbox_id(self) -> str | None:
        """Id of the running Modal sandbox, if any."""
        return self._sandbox.object_id if self._sandbox is not None else None

    def start(self, task: Task) -> None:
        import modal
        import modal.exception

        if self._sandbox is not None:
            raise SandboxError("a sandbox is already running; stop it first")
        if task.analysis_runs is not None:
            raise SandboxError("the analyse tool needs the Docker backend")
        try:
            app = modal.App.lookup(self._app_name, create_if_missing=True)
            self._sandbox = modal.Sandbox.create(
                *drop_privileges(
                    ExecUser.TOOLS.value, USER_IDS[ExecUser.TOOLS], TOOL_SERVER_COMMAND
                ),
                app=app,
                image=modal_image(self._image),
                # Modal ends the sandbox itself even if this process dies.
                timeout=self._limits.wall_clock_s + 60,
                cpu=self._limits.cpus,
                memory=self._limits.memory_bytes // 1024**2,
                workdir="/workspace",
                env={"FRONTIERCAD_TOOLS": ",".join(task.tool_allowlist)},
                block_network=not self._domains,
                outbound_domain_allowlist=self._domains or None,
            )
        except modal.exception.Error as exc:
            self.stop()
            raise SandboxError(f"cannot start Modal sandbox: {exc}") from exc
        self._deadline = time.monotonic() + self._limits.wall_clock_s
        try:
            self._wait_until_ready()
        except SandboxError:
            self.stop()
            raise

    def exec(
        self,
        command: Sequence[str],
        *,
        user: ExecUser = ExecUser.TOOLS,
        env: Mapping[str, str] | None = None,
        workdir: str | None = None,
        timeout_s: float | None = None,
    ) -> ExecResult:
        import modal.exception

        sandbox = self._require_sandbox()
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise SandboxTimeoutError("the sandbox wall-clock limit has been used up")
        limit = max(remaining if timeout_s is None else min(timeout_s, remaining), 1.0)
        wrapped = drop_privileges(
            user.value, USER_IDS[user], ["timeout", "--signal=KILL", f"{limit:.0f}", *command]
        )
        try:
            process = sandbox.exec(
                *wrapped,
                workdir=workdir,
                env=dict(env) if env else None,
                timeout=int(limit) + 30,
            )
            stdout = process.stdout.read()
            stderr = process.stderr.read()
            exit_code = process.wait()
        except modal.exception.Error as exc:
            raise SandboxError(f"exec failed: {exc}") from exc
        return ExecResult(
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            # -1 is Modal's own exec timeout, the backstop behind coreutils `timeout`.
            timed_out=exit_code in (KILLED_BY_TIMEOUT, -1),
        )

    def copy_in(self, source: Path, destination: str) -> None:
        import modal.exception

        sandbox = self._require_sandbox()
        members = files_to_copy(source)
        targets = [f"{destination.rstrip('/')}/{relative}" for _, relative in members]
        try:
            for (path, _), target in zip(members, targets, strict=True):
                sandbox.filesystem.make_directory(target.rsplit("/", 1)[0], create_parents=True)
                sandbox.filesystem.write_bytes(path.read_bytes(), target)
            if targets:
                # Files arrive owned by root; hand them to the tool user.
                uid = USER_IDS[ExecUser.TOOLS]
                sandbox.exec("chown", f"{uid}:{uid}", *targets).wait()
        except modal.exception.Error as exc:
            raise SandboxError(f"copy into {destination} failed: {exc}") from exc

    def copy_out(self, source: str, destination: Path) -> None:
        import modal.exception

        sandbox = self._require_sandbox()
        try:
            data = sandbox.filesystem.read_bytes(source)
        except modal.exception.SandboxFilesystemNotFoundError as exc:
            raise FileNotFoundError(f"not found in sandbox: {source}") from exc
        except modal.exception.Error as exc:
            raise SandboxError(f"copy out of {source} failed: {exc}") from exc
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)

    def stop(self) -> None:
        import modal.exception

        sandbox, self._sandbox = self._sandbox, None
        if sandbox is not None:
            with contextlib.suppress(modal.exception.Error):
                sandbox.terminate()

    def _require_sandbox(self) -> modal.Sandbox:
        if self._sandbox is None:
            raise SandboxError("no sandbox is running")
        return self._sandbox

    def _wait_until_ready(self) -> None:
        """Block until the tool server inside the sandbox answers."""
        deadline = time.monotonic() + READY_TIMEOUT_S
        last = ""
        while time.monotonic() < deadline:
            if self._require_sandbox().poll() is not None:
                raise SandboxError("Modal sandbox exited during start-up")
            result = self.exec([*TOOL_CLIENT_COMMAND, "ping"], timeout_s=30.0)
            if result.exit_code == 0:
                return
            last = result.stderr[-500:]
            time.sleep(1.0)
        raise SandboxError(f"tool server did not become ready: {last}")
