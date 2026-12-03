from __future__ import annotations

import hashlib
import json
from collections.abc import Generator
from pathlib import Path

import docker
import docker.errors
import pytest
from pydantic import ValidationError

from frontiercad.canary import CANARY_STRING
from frontiercad.harness.sandbox_tools import SandboxToolClient
from frontiercad.sandbox import (
    AGENT_WORKDIR,
    DELIVERABLE_PATH,
    WORKSPACE,
    ExecResult,
    ExecUser,
    ResourceLimits,
    SandboxBackend,
    SandboxError,
    SandboxTimeoutError,
)
from frontiercad.sandbox.local_docker import LocalDockerBackend
from frontiercad.tasks.models import Task
from frontiercad.tasks.sources import TaskSource
from tests.conftest import SAMPLE_TASK_ID, SAMPLES_DIR
from tests.fakes import FakeSandbox

PROBE = """
import urllib.request
for url in ("https://api.anthropic.com/v1/models", "https://example.com/"):
    try:
        urllib.request.urlopen(url, timeout=15)
        print(url, "OK")
    except Exception as exc:
        print(url, type(exc).__name__, exc)
"""


class TestModels:
    def test_resource_limits(self) -> None:
        limits = ResourceLimits()
        assert (limits.cpus, limits.memory_bytes, limits.wall_clock_s) == (2.0, 2 * 1024**3, 1800)
        with pytest.raises(ValidationError):
            ResourceLimits(cpus=0)
        with pytest.raises(ValidationError):
            ResourceLimits(wall_clock_s=0)

    def test_exec_result_and_users(self) -> None:
        result = ExecResult(exit_code=0, stdout="a", stderr="b")
        assert not result.timed_out
        assert {user.value for user in ExecUser} == {"sandbox", "agent"}
        assert f"{WORKSPACE}/out/result.step" == DELIVERABLE_PATH
        assert issubclass(SandboxTimeoutError, SandboxError)


class TestSession:
    def test_session_always_stops_the_sandbox(
        self, sample_source: TaskSource, tmp_path: Path
    ) -> None:
        task = sample_source.load_task(SAMPLE_TASK_ID)
        sandbox = FakeSandbox(tmp_path)
        assert isinstance(sandbox, SandboxBackend)
        with pytest.raises(RuntimeError), sandbox.session(task):
            assert sandbox.running
            raise RuntimeError("boom")
        assert not sandbox.running
        assert (sandbox.starts, sandbox.stops) == (1, 1)


def test_local_docker_backend_reports_a_missing_image(sample_source: TaskSource) -> None:
    try:
        docker.from_env().close()
    except docker.errors.DockerException:
        pytest.skip("no Docker daemon")
    backend = LocalDockerBackend(image="frontiercad-no-such-image:0")
    with pytest.raises(SandboxError, match="not found"):
        backend.start(sample_source.load_task(SAMPLE_TASK_ID))
    assert backend.container_id is None
    backend.stop()


def test_operations_need_a_running_sandbox(tmp_path: Path) -> None:
    backend = LocalDockerBackend()
    with pytest.raises(SandboxError, match="no sandbox is running"):
        backend.exec(["true"])
    with pytest.raises(SandboxError, match="no sandbox is running"):
        backend.copy_in(tmp_path, WORKSPACE)
    with pytest.raises(SandboxError, match="no sandbox is running"):
        backend.copy_out(DELIVERABLE_PATH, tmp_path / "x")


@pytest.fixture
def sample_task(sample_source: TaskSource) -> Task:
    return sample_source.load_task(SAMPLE_TASK_ID)


@pytest.fixture
def sandbox(sample_task: Task, sample_source: TaskSource) -> Generator[LocalDockerBackend]:
    """A started sandbox for the sample task, with its inputs copied in as the runner does."""
    backend = LocalDockerBackend(limits=ResourceLimits(wall_clock_s=300))
    with backend.session(sample_task):
        with sample_source.inputs(sample_task.id) as inputs:
            backend.copy_in(inputs, WORKSPACE)
        yield backend


def _find_all_files(backend: LocalDockerBackend) -> str:
    listing = backend.exec(
        ["find", "/", "-xdev", "-type", "f", "-not", "-path", "/proc/*", "-not", "-path", "/sys/*"],
        user=ExecUser.TOOLS,
    )
    return listing.stdout


@pytest.mark.docker
class TestLocalDockerBackend:
    def test_exec_separates_streams_and_reports_exit_status(
        self, sandbox: LocalDockerBackend
    ) -> None:
        result = sandbox.exec(["sh", "-c", "echo out; echo err >&2; exit 3"])
        assert (result.exit_code, result.stdout, result.stderr) == (3, "out\n", "err\n")
        assert not result.timed_out

    def test_runs_as_unprivileged_users(self, sandbox: LocalDockerBackend) -> None:
        assert sandbox.exec(["id", "-un"]).stdout.strip() == "sandbox"
        assert sandbox.exec(["id", "-un"], user=ExecUser.AGENT).stdout.strip() == "agent"
        assert sandbox.exec(["id", "-u"]).stdout.strip() != "0"

    def test_exec_timeout(self, sandbox: LocalDockerBackend) -> None:
        result = sandbox.exec(["sleep", "30"], timeout_s=1)
        assert result.timed_out

    def test_exec_env_is_per_process(self, sandbox: LocalDockerBackend) -> None:
        shown = sandbox.exec(["printenv", "ONLY_HERE"], env={"ONLY_HERE": "yes"})
        assert shown.stdout.strip() == "yes"
        assert sandbox.exec(["printenv", "ONLY_HERE"]).exit_code != 0

    def test_inputs_are_in_the_workspace(self, sandbox: LocalDockerBackend) -> None:
        listing = sandbox.exec(["find", WORKSPACE, "-type", "f"]).stdout.split()
        assert listing == [f"{WORKSPACE}/mating_part.step"]

    def test_copy_out_round_trip(self, sandbox: LocalDockerBackend, tmp_path: Path) -> None:
        sandbox.exec(["sh", "-c", f"mkdir -p {WORKSPACE}/out && echo data > {DELIVERABLE_PATH}"])
        sandbox.copy_out(DELIVERABLE_PATH, tmp_path / "got" / "result.step")
        assert (tmp_path / "got" / "result.step").read_text() == "data\n"
        with pytest.raises(FileNotFoundError):
            sandbox.copy_out(f"{WORKSPACE}/out/missing.step", tmp_path / "missing.step")

    def test_tools_work_through_the_tool_server(
        self, sandbox: LocalDockerBackend, sample_task: Task
    ) -> None:
        client = SandboxToolClient(sandbox)
        assert {spec.name for spec in client.list_tools()} == set(sample_task.tool_allowlist)
        code = "import cadquery as cq\nresult = cq.importers.importStep('mating_part.step')"
        ran = client.call("run_code", {"code": code})
        assert not ran.is_error
        handle = json.loads(ran.text)["handle"]
        rendered = client.call("render", {"handle": handle, "views": ["iso"]})
        assert len(rendered.images) == 1
        assert client.call("measure", {"handle": "s-nope"}).is_error

    def test_agent_workdir_is_empty_with_no_claude_settings(
        self, sandbox: LocalDockerBackend
    ) -> None:
        listing = sandbox.exec(["ls", "-A", AGENT_WORKDIR], user=ExecUser.AGENT)
        assert listing.stdout.strip() == ""
        found = sandbox.exec(
            ["find", "/home", "/workspace", "/etc", "-name", "CLAUDE.md", "-o", "-name", ".claude*"]
        )
        assert found.stdout.strip() == ""

    def test_container_is_destroyed_on_stop(self, sample_task: Task) -> None:
        backend = LocalDockerBackend()
        backend.start(sample_task)
        container_id = backend.container_id
        assert container_id is not None
        backend.stop()
        assert backend.container_id is None
        client = docker.from_env()
        try:
            with pytest.raises(docker.errors.NotFound):
                client.containers.get(container_id)
        finally:
            client.close()

    def test_limits_are_applied_to_the_container(self, sandbox: LocalDockerBackend) -> None:
        container_id = sandbox.container_id
        assert container_id is not None
        client = docker.from_env()
        try:
            host_config = client.containers.get(container_id).attrs["HostConfig"]
        finally:
            client.close()
        assert host_config["NanoCpus"] == 2_000_000_000
        assert host_config["Memory"] == 2 * 1024**3
        assert host_config["PidsLimit"] == 512
        assert host_config["CapDrop"] == ["ALL"]
        assert host_config["NetworkMode"] == "none"

    def test_no_network_without_an_egress_allowlist(self, sandbox: LocalDockerBackend) -> None:
        for user in ExecUser:
            output = sandbox.exec(["python", "-c", PROBE], user=user).stdout
            assert "OK" not in output
            assert output.count("URLError") == 2

    def test_wall_clock_limit(self, sample_task: Task) -> None:
        backend = LocalDockerBackend(limits=ResourceLimits(wall_clock_s=1))
        try:
            with pytest.raises(SandboxError):
                # Start-up alone takes longer than one second.
                backend.start(sample_task)
                backend.exec(["sleep", "5"])
                backend.exec(["true"])
        finally:
            backend.stop()


@pytest.mark.docker
class TestEgressRestriction:
    def test_agent_reaches_only_the_allowlisted_host(self, sample_task: Task) -> None:
        backend = LocalDockerBackend(egress_allowlist=("api.anthropic.com:443",))
        with backend.session(sample_task):
            agent = backend.exec(["python", "-c", PROBE], user=ExecUser.AGENT).stdout.splitlines()
            tools = backend.exec(["python", "-c", PROBE], user=ExecUser.TOOLS).stdout
        # The model API answers (401 without a key): the tunnel works.
        assert agent[0].startswith("https://api.anthropic.com/v1/models HTTPError")
        # Anything else is refused by the proxy.
        assert "403 Forbidden" in agent[1]
        # The tool user, which runs the agent's code, has no way out at all.
        assert "OK" not in tools
        assert "HTTPError" not in tools


@pytest.mark.docker
class TestHiddenFilesNeverEnterTheSandbox:
    """Proof on a real container: nothing under hidden/ is present in the agent container."""

    def test_no_hidden_file_name_or_content_is_in_the_container(
        self, sandbox: LocalDockerBackend
    ) -> None:
        hidden_dir = SAMPLES_DIR / SAMPLE_TASK_ID / "hidden"
        hidden_files = sorted(p for p in hidden_dir.rglob("*") if p.is_file())
        assert {p.name for p in hidden_files} >= {"grader.json", "reference.py", "reference.step"}

        # Exercise the sandbox the way a rollout does before looking.
        client = SandboxToolClient(sandbox)
        client.call("list_files", {})
        client.call(
            "run_code", {"code": "import cadquery as cq\nresult = cq.Workplane().box(1, 1, 1)"}
        )

        paths = _find_all_files(sandbox).splitlines()
        assert len(paths) > 1000, "the file listing should cover the whole container"
        # By name, wherever a rollout can put files. (mating_part.step is also a task
        # input; library directories are compared by content below, since a name
        # like reference.py is not unique to this benchmark.)
        writable = ("/workspace/", "/home/", "/tmp/", "/var/")
        names = {Path(path).name for path in paths if path.startswith(writable)}
        for hidden in hidden_files:
            if hidden.name != "mating_part.step":
                assert hidden.name not in names, hidden.name

        # By content: no file in the container has the bytes of a hidden-only file.
        inputs = {p.read_bytes() for p in (SAMPLES_DIR / SAMPLE_TASK_ID / "inputs").iterdir()}
        hidden_only = [p for p in hidden_files if p.read_bytes() not in inputs]
        sizes = {p.stat().st_size for p in hidden_only}
        size_args = " -o ".join(f"-size {size}c" for size in sorted(sizes))
        same_size = sandbox.exec(
            [
                "sh",
                "-c",
                f"find / -xdev -type f \\( {size_args} \\) -not -path '/proc/*' "
                "-exec sha256sum {} +",
            ]
        ).stdout
        for hidden in hidden_only:
            assert hashlib.sha256(hidden.read_bytes()).hexdigest() not in same_size, hidden.name

    def test_grader_config_text_is_nowhere_in_the_container(
        self, sandbox: LocalDockerBackend
    ) -> None:
        # Strings that only occur in the hidden grader config and reference solution.
        for needle in ("hole_axes_aligned", "max_common_volume_mm3", "Reference solution for"):
            found = sandbox.exec(
                [
                    "grep",
                    "-rIl",
                    "--exclude-dir=proc",
                    "--exclude-dir=sys",
                    needle,
                    "/workspace",
                    "/home",
                    "/tmp",
                    "/var",
                    "/opt/frontiercad",
                    "/etc",
                ]
            )
            assert found.stdout.strip() == "", (needle, found.stdout)

    def test_canary_appears_only_where_a_task_input_would_carry_it(
        self, sandbox: LocalDockerBackend
    ) -> None:
        found = sandbox.exec(["grep", "-rIl", CANARY_STRING, "/workspace", "/home", "/tmp", "/var"])
        assert found.stdout.strip() == ""
