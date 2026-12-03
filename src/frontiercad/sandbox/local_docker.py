"""A sandbox backend on the local Docker daemon."""

from __future__ import annotations

import contextlib
import io
import itertools
import os
import tarfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import docker
import docker.errors
from docker.models.containers import Container
from docker.models.networks import Network
from docker.models.volumes import Volume
from docker.types import EndpointConfig

from frontiercad.sandbox.base import (
    IMAGE_PYTHON,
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

DEFAULT_SANDBOX_IMAGE = "frontiercad-sandbox:0.1.0"
# The analysis service runs from the grader image: it has the solver and no agent tooling.
DEFAULT_ANALYSIS_IMAGE = "frontiercad-grader:0.1.0"
ANALYSIS_DIR = "/analysis"
ANALYSIS_SERVICE = "frontiercad.verifiers.analysis_service"
PROXY_ALIAS = "egress-proxy"
PROXY_PORT = 3128
PROXY_SCRIPT = "/opt/frontiercad/egress_proxy.py"
READY_TIMEOUT_S = 90.0
LABEL = "org.frontiercad.sandbox"


class LocalDockerBackend(SandboxBackend):
    """Runs each sandbox as a container with CPU, memory, process and wall-clock limits.

    Network policy: with an empty ``egress_allowlist`` the container has no network at
    all. Otherwise it is attached only to an internal Docker network (no route to the
    internet) together with a sidecar CONNECT proxy that tunnels to the allowlisted
    ``host:port`` destinations and nothing else; the proxy address is given only to
    processes run as the agent user.

    A task with ``analysis_runs`` also gets an analysis container with no network. It
    shares one volume with the sandbox and keeps the count of analyses used, so nothing
    run in the sandbox can reset it.
    """

    _counter = itertools.count()

    def __init__(
        self,
        image: str = DEFAULT_SANDBOX_IMAGE,
        limits: ResourceLimits | None = None,
        egress_allowlist: Sequence[str] = (),
        analysis_image: str = DEFAULT_ANALYSIS_IMAGE,
    ) -> None:
        self._image = image
        self._analysis_image = analysis_image
        self._analysis: Container | None = None
        self._volume: Volume | None = None
        self._limits = limits if limits is not None else ResourceLimits()
        self._egress_allowlist = tuple(egress_allowlist)
        self._client: docker.DockerClient | None = None
        self._container: Container | None = None
        self._proxy: Container | None = None
        self._network: Network | None = None
        self._deadline = 0.0

    @property
    def container_id(self) -> str | None:
        """Id of the running sandbox container, if any."""
        container = self._container
        return container.id if container is not None else None

    def start(self, task: Task) -> None:
        if self._container is not None:
            raise SandboxError("a sandbox is already running; stop it first")
        try:
            client = docker.from_env()
            self._client = client
            client.images.get(self._image)
        except docker.errors.ImageNotFound as exc:
            raise SandboxError(
                f"sandbox image {self._image!r} not found; build it with `make images`"
            ) from exc
        except docker.errors.DockerException as exc:
            raise SandboxError(f"cannot reach the Docker daemon: {exc}") from exc

        name = f"frontiercad-{os.getpid()}-{next(self._counter)}"
        labels = {LABEL: task.id}
        lifetime = self._limits.wall_clock_s + 60
        try:
            network_name: str | None = None
            if self._egress_allowlist:
                network_name = f"{name}-net"
                self._network = client.networks.create(
                    network_name, driver="bridge", internal=True, labels=labels
                )
                self._proxy = client.containers.run(
                    self._image,
                    command=["timeout", "--signal=KILL", str(lifetime), IMAGE_PYTHON, PROXY_SCRIPT]
                    + [arg for dest in self._egress_allowlist for arg in ("--allow", dest)],
                    name=f"{name}-proxy",
                    detach=True,
                    user=ExecUser.TOOLS.value,
                    # Two networks from creation: the internal one the sandbox lives
                    # on (under a fixed alias) and the default bridge for the way out.
                    network=network_name,
                    networking_config={
                        network_name: EndpointConfig(client.api.api_version, aliases=[PROXY_ALIAS]),
                        "bridge": EndpointConfig(client.api.api_version),
                    },
                    cap_drop=["ALL"],
                    security_opt=["no-new-privileges"],
                    mem_limit=256 * 1024**2,
                    pids_limit=64,
                    labels=labels,
                )

            volumes: dict[str, dict[str, str]] = {}
            if task.analysis_runs is not None:
                self._volume = client.volumes.create(name=f"{name}-analysis", labels=labels)
                volumes = {self._volume.name: {"bind": ANALYSIS_DIR, "mode": "rw"}}
                # Started first: a new volume takes its ownership from this image.
                self._analysis = client.containers.run(
                    self._analysis_image,
                    command=[
                        "timeout",
                        "--signal=KILL",
                        str(lifetime),
                        IMAGE_PYTHON,
                        "-m",
                        ANALYSIS_SERVICE,
                        "--dir",
                        ANALYSIS_DIR,
                        "--limit",
                        str(task.analysis_runs),
                    ],
                    name=f"{name}-analysis",
                    detach=True,
                    network_mode="none",
                    volumes=volumes,
                    nano_cpus=int(self._limits.cpus * 1e9),
                    mem_limit=self._limits.memory_bytes,
                    memswap_limit=self._limits.memory_bytes,
                    pids_limit=self._limits.pids,
                    cap_drop=["ALL"],
                    security_opt=["no-new-privileges"],
                    labels=labels,
                )

            self._container = client.containers.run(
                self._image,
                # The container removes itself from the picture even if the host dies.
                command=["timeout", "--signal=KILL", str(lifetime), *TOOL_SERVER_COMMAND],
                name=name,
                detach=True,
                user=ExecUser.TOOLS.value,
                environment={"FRONTIERCAD_TOOLS": ",".join(task.tool_allowlist)},
                network=network_name,
                network_mode=None if network_name else "none",
                volumes=volumes,
                nano_cpus=int(self._limits.cpus * 1e9),
                mem_limit=self._limits.memory_bytes,
                memswap_limit=self._limits.memory_bytes,
                pids_limit=self._limits.pids,
                cap_drop=["ALL"],
                security_opt=["no-new-privileges"],
                labels=labels,
            )
        except docker.errors.DockerException as exc:
            self.stop()
            raise SandboxError(f"cannot start sandbox: {exc}") from exc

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
        container = self._require_container()
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise SandboxTimeoutError("the sandbox wall-clock limit has been used up")
        limit = remaining if timeout_s is None else min(timeout_s, remaining)
        environment = dict(env) if env is not None else {}
        if user is ExecUser.AGENT and self._proxy is not None:
            proxy_url = f"http://{PROXY_ALIAS}:{PROXY_PORT}"
            environment |= {
                "HTTPS_PROXY": proxy_url,
                "HTTP_PROXY": proxy_url,
                "NO_PROXY": "127.0.0.1,localhost",
            }
        try:
            ran = container.exec_run(
                ["timeout", "--signal=KILL", f"{max(limit, 1.0):.0f}", *command],
                user=user.value,
                environment=environment,
                workdir=workdir,
                demux=True,
            )
        except docker.errors.DockerException as exc:
            raise SandboxError(f"exec failed: {exc}") from exc
        # demux=True gives a pair of byte strings, either of which may be None.
        stdout, stderr = cast("tuple[bytes | None, bytes | None]", ran.output)
        exit_code = ran.exit_code if ran.exit_code is not None else -1
        return ExecResult(
            exit_code=exit_code,
            stdout=(stdout or b"").decode("utf-8", errors="replace"),
            stderr=(stderr or b"").decode("utf-8", errors="replace"),
            timed_out=exit_code == KILLED_BY_TIMEOUT,
        )

    def copy_in(self, source: Path, destination: str) -> None:
        container = self._require_container()
        members = files_to_copy(source)
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            for path, arcname in members:
                info = tarfile.TarInfo(arcname)
                info.size = path.stat().st_size
                info.mode = 0o644
                info.uid = info.gid = USER_IDS[ExecUser.TOOLS]
                with path.open("rb") as handle:
                    archive.addfile(info, handle)
        try:
            container.put_archive(destination, buffer.getvalue())
        except docker.errors.DockerException as exc:
            raise SandboxError(f"copy into {destination} failed: {exc}") from exc

    def copy_out(self, source: str, destination: Path) -> None:
        container = self._require_container()
        try:
            stream, _ = container.get_archive(source)
            data = b"".join(stream)
        except docker.errors.NotFound as exc:
            raise FileNotFoundError(f"not found in sandbox: {source}") from exc
        except docker.errors.DockerException as exc:
            raise SandboxError(f"copy out of {source} failed: {exc}") from exc
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            regular = [m for m in archive.getmembers() if m.isfile()]
            if len(regular) != 1:
                raise SandboxError(f"{source} is not a single regular file")
            extracted = archive.extractfile(regular[0])
            if extracted is None:
                raise SandboxError(f"cannot read {source} from the sandbox archive")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(extracted.read())

    def stop(self) -> None:
        for container in (self._container, self._proxy, self._analysis):
            if container is not None:
                with contextlib.suppress(docker.errors.DockerException):
                    container.remove(force=True, v=True)
        if self._volume is not None:
            with contextlib.suppress(docker.errors.DockerException):
                self._volume.remove(force=True)
        if self._network is not None:
            with contextlib.suppress(docker.errors.DockerException):
                self._network.remove()
        if self._client is not None:
            with contextlib.suppress(docker.errors.DockerException):
                self._client.close()
        self._container = self._proxy = self._analysis = None
        self._volume = self._network = self._client = None

    def _require_container(self) -> Container:
        if self._container is None:
            raise SandboxError("no sandbox is running")
        return self._container

    def _wait_until_ready(self) -> None:
        """Block until the tool server inside the container answers a ping."""
        deadline = time.monotonic() + READY_TIMEOUT_S
        last = ""
        while time.monotonic() < deadline:
            container = self._require_container()
            container.reload()
            if container.status != "running":
                logs = container.logs(tail=20).decode("utf-8", errors="replace")
                raise SandboxError(f"sandbox container exited during start-up: {logs}")
            result = self.exec([*TOOL_CLIENT_COMMAND, "ping"], timeout_s=20.0)
            if result.exit_code == 0:
                return
            last = result.stderr[-500:]
            time.sleep(0.5)
        raise SandboxError(f"tool server did not become ready: {last}")
