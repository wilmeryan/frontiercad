"""The Modal backends.

Pure logic is tested everywhere. Tests marked ``modal`` create real Modal sandboxes
(which costs money) and only run when ``FRONTIERCAD_MODAL_TESTS=1`` is set.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Generator
from pathlib import Path

import modal
import pytest

from frontiercad.cli import build_parser
from frontiercad.harness.sandbox_tools import SandboxToolClient
from frontiercad.results import InProcessGradingBackend, ModalGradingBackend
from frontiercad.sandbox import (
    DELIVERABLE_PATH,
    WORKSPACE,
    ExecUser,
    ResourceLimits,
    SandboxBackend,
    SandboxError,
)
from frontiercad.sandbox.modal_backend import (
    ModalBackend,
    allowlist_domains,
    drop_privileges,
    modal_image,
)
from frontiercad.tasks.models import Task
from frontiercad.tasks.sources import TaskSource
from tests import solutions
from tests.conftest import REPO_ROOT, SAMPLE_TASK_ID, SAMPLES_DIR, StepBuilder

PROBE = """
import urllib.request
for url in ("https://api.anthropic.com/v1/models", "https://example.com/"):
    try:
        urllib.request.urlopen(url, timeout=15)
        print(url, "OK")
    except Exception as exc:
        print(url, type(exc).__name__, exc)
"""


def test_drop_privileges_wraps_the_command() -> None:
    wrapped = drop_privileges("agent", 1001, ["claude", "-p", "hi"])
    assert wrapped[-3:] == ["claude", "-p", "hi"]
    assert {"HOME=/home/agent", "--reuid=1001", "--regid=1001", "--no-new-privs"} <= set(wrapped)
    assert wrapped[wrapped.index("--") + 1] == "claude"


def test_allowlist_domains() -> None:
    assert allowlist_domains(()) == []
    assert allowlist_domains(("api.anthropic.com:443",)) == ["api.anthropic.com"]
    with pytest.raises(SandboxError, match="port 443"):
        allowlist_domains(("example.com:80",))


def test_modal_image_accepts_a_dockerfile_or_a_registry_reference() -> None:
    built = modal_image("docker/sandbox.Dockerfile", context_dir=REPO_ROOT)
    pulled = modal_image("ghcr.io/example/frontiercad-sandbox:0.1.0")
    assert isinstance(built, modal.Image)
    assert isinstance(pulled, modal.Image)


def test_backend_needs_a_running_sandbox(tmp_path: Path) -> None:
    backend = ModalBackend()
    assert isinstance(backend, SandboxBackend)
    assert backend.sandbox_id is None
    with pytest.raises(SandboxError, match="no sandbox is running"):
        backend.exec(["true"])
    with pytest.raises(SandboxError, match="no sandbox is running"):
        backend.copy_in(tmp_path, WORKSPACE)
    with pytest.raises(SandboxError, match="no sandbox is running"):
        backend.copy_out(DELIVERABLE_PATH, tmp_path / "x")
    backend.stop()


def test_cli_selects_the_modal_backend() -> None:
    run = build_parser().parse_args(
        ["run", "--source", "samples", "--harness", "api", "--model", "m", "--backend", "modal"]
    )
    assert (run.backend, run.modal_app, run.sandbox_image) == ("modal", "frontiercad", None)
    score = build_parser().parse_args(
        ["score", "--source", "s", "--deliverables", "d", "--out", "o", "--backend", "modal"]
    )
    assert score.backend == "modal"
    assert (
        build_parser()
        .parse_args(["score", "--source", "s", "--deliverables", "d", "--out", "o"])
        .backend
        == "docker"
    )


live = pytest.mark.skipif(
    os.environ.get("FRONTIERCAD_MODAL_TESTS") != "1",
    reason="set FRONTIERCAD_MODAL_TESTS=1 to run tests that create Modal sandboxes",
)


@pytest.fixture(scope="module")
def sandbox(sample_source: TaskSource) -> Generator[ModalBackend]:
    """One Modal sandbox for the sample task (network blocked), with its inputs copied in."""
    task: Task = sample_source.load_task(SAMPLE_TASK_ID)
    backend = ModalBackend(limits=ResourceLimits(wall_clock_s=900))
    with backend.session(task):
        with sample_source.inputs(task.id) as inputs:
            backend.copy_in(inputs, WORKSPACE)
        yield backend


@live
@pytest.mark.modal
class TestModalBackendLive:
    def test_exec_users_streams_and_timeout(self, sandbox: ModalBackend) -> None:
        result = sandbox.exec(["sh", "-c", "echo out; echo err >&2; exit 3"])
        assert (result.exit_code, result.stdout, result.stderr) == (3, "out\n", "err\n")
        assert sandbox.exec(["id", "-un"]).stdout.strip() == "sandbox"
        assert sandbox.exec(["id", "-un"], user=ExecUser.AGENT).stdout.strip() == "agent"
        assert sandbox.exec(["sleep", "30"], timeout_s=2).timed_out

    def test_privileges_cannot_be_regained(self, sandbox: ModalBackend) -> None:
        for user in ExecUser:
            assert (
                sandbox.exec(["sh", "-c", "touch /root/x || echo denied"], user=user).stdout.strip()
                == "denied"
            )

    def test_exec_env_is_per_process_and_unreadable_by_the_tool_user(
        self, sandbox: ModalBackend
    ) -> None:
        sandbox.exec(
            ["sh", "-c", "sleep 30 &"], user=ExecUser.AGENT, env={"PROBE_SECRET": "hunter2-hunter2"}
        )
        assert sandbox.exec(["printenv", "PROBE_SECRET"]).exit_code != 0
        scan = (
            "for p in /proc/[0-9]*; do grep -a -l PROBE_SECRET $p/environ 2>/dev/null; done; true"
        )
        assert sandbox.exec(["sh", "-c", scan], user=ExecUser.TOOLS).stdout.strip() == ""

    def test_tools_and_copy_out(self, sandbox: ModalBackend, tmp_path: Path) -> None:
        client = SandboxToolClient(sandbox)
        code = (SAMPLES_DIR / SAMPLE_TASK_ID / "hidden" / "reference.py").read_text()
        handle = json.loads(client.call("run_code", {"code": code}).text)["handle"]
        assert len(client.call("render", {"handle": handle, "views": ["iso"]}).images) == 1
        assert not client.call(
            "export_step", {"handle": handle, "filename": "result.step"}
        ).is_error
        sandbox.copy_out(DELIVERABLE_PATH, tmp_path / "result.step")
        assert (tmp_path / "result.step").stat().st_size > 1000
        with pytest.raises(FileNotFoundError):
            sandbox.copy_out(f"{WORKSPACE}/out/missing.step", tmp_path / "missing.step")

    def test_network_is_blocked_without_an_allowlist(self, sandbox: ModalBackend) -> None:
        output = sandbox.exec(["python", "-c", PROBE], user=ExecUser.AGENT).stdout
        assert "OK" not in output
        assert "HTTPError" not in output

    def test_hidden_files_are_not_in_the_sandbox(self, sandbox: ModalBackend) -> None:
        hidden_dir = SAMPLES_DIR / SAMPLE_TASK_ID / "hidden"
        inputs = {p.read_bytes() for p in (SAMPLES_DIR / SAMPLE_TASK_ID / "inputs").iterdir()}
        hidden_only = [
            p for p in hidden_dir.rglob("*") if p.is_file() and p.read_bytes() not in inputs
        ]
        sizes = " -o ".join(f"-size {p.stat().st_size}c" for p in hidden_only)
        hashes = sandbox.exec(
            [
                "sh",
                "-c",
                f"find / -xdev -type f \\( {sizes} \\) -not -path '/proc/*' -exec sha256sum {{}} +",
            ]
        ).stdout
        for path in hidden_only:
            assert hashlib.sha256(path.read_bytes()).hexdigest() not in hashes, path.name
        listing = sandbox.exec(
            ["find", WORKSPACE, "/home", "/tmp", "-type", "f", "-name", "grader.json"]
        )
        assert listing.stdout.strip() == ""


@live
@pytest.mark.modal
def test_allowlisted_domain_is_the_only_way_out(sample_source: TaskSource) -> None:
    backend = ModalBackend(egress_allowlist=("api.anthropic.com:443",))
    with backend.session(sample_source.load_task(SAMPLE_TASK_ID)):
        lines = backend.exec(["python", "-c", PROBE], user=ExecUser.AGENT).stdout.splitlines()
    assert lines[0].startswith("https://api.anthropic.com/v1/models HTTPError")  # reached; 401
    assert "OK" not in lines[1]
    assert "HTTPError" not in lines[1]


@live
@pytest.mark.modal
def test_modal_grading_matches_in_process_grading(
    sample_source: TaskSource, reference_step: Path, build_step: StepBuilder
) -> None:
    config = sample_source.grader_config(SAMPLE_TASK_ID)
    block = build_step(solutions.SOLID_BLOCK, "solid-block.step")
    with sample_source.hidden(SAMPLE_TASK_ID) as hidden:
        for candidate, score in ((reference_step, 1.0), (block, 0.0)):
            remote = ModalGradingBackend().grade(config, candidate, hidden)
            local = InProcessGradingBackend().grade(config, candidate, hidden)
            assert remote.score == score
            assert [(r.name, r.passed) for r in remote.results] == [
                (r.name, r.passed) for r in local.results
            ]
