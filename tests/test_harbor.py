"""The Harbor task export."""

from __future__ import annotations

import asyncio
import hashlib
import os
import sys
import tomllib
from pathlib import Path

import pytest
from fastmcp import Client
from fastmcp.client.transports import StdioTransport

from frontiercad.cli import main
from frontiercad.harbor import HarborExporter, HarborExportError
from frontiercad.tasks.sources import TaskSource
from tests.conftest import REPO_ROOT, SAMPLE_TASK_ID, SAMPLES_DIR


@pytest.fixture
def exported(sample_source: TaskSource, tmp_path: Path) -> Path:
    (task_dir,) = HarborExporter(sample_source, REPO_ROOT).export(tmp_path / "harbor")
    return task_dir


def test_layout_and_task_config(exported: Path, sample_source: TaskSource) -> None:
    assert exported.name == SAMPLE_TASK_ID
    for name in (
        "instruction.md",
        "environment/Dockerfile",
        "environment/inputs/mating_part.step",
        "environment/src/frontiercad/tools/server.py",
        "tests/Dockerfile",
        "tests/test.sh",
        "tests/grader.json",
        "tests/hidden/reference.step",
        "solution/solve.sh",
        "solution/reference.py",
    ):
        assert (exported / name).is_file(), name

    config = tomllib.loads((exported / "task.toml").read_text())
    task = sample_source.load_task(SAMPLE_TASK_ID)
    assert config["artifacts"] == ["/workspace/out/result.step"]
    assert config["task"]["name"] == f"frontiercad/{SAMPLE_TASK_ID}"
    assert config["metadata"]["bundle_checksum"] == sample_source.checksum
    assert config["agent"]["user"] == "sandbox"
    assert config["environment"]["env"]["FRONTIERCAD_TOOLS"] == ",".join(task.tool_allowlist)
    (server,) = config["environment"]["mcp_servers"]
    assert (server["transport"], server["args"][-1]) == ("stdio", "stdio")
    # Grading is isolated: its own container, with no network.
    assert config["verifier"]["environment_mode"] == "separate"
    assert config["verifier"]["environment"]["network_mode"] == "no-network"

    instruction = (exported / "instruction.md").read_text()
    assert task.prompt.strip() in instruction
    assert "/workspace/out/result.step" in instruction


def test_nothing_hidden_is_in_what_the_agent_container_is_built_from(exported: Path) -> None:
    task_dir = SAMPLES_DIR / SAMPLE_TASK_ID
    inputs = {p.read_bytes() for p in (task_dir / "inputs").iterdir()}
    hidden_only = {
        hashlib.sha256(p.read_bytes()).hexdigest(): p.name
        for p in (task_dir / "hidden").rglob("*")
        if p.is_file() and p.read_bytes() not in inputs
    }
    assert hidden_only
    agent_visible = [exported / "instruction.md", exported / "task.toml"]
    agent_visible += [p for p in (exported / "environment").rglob("*") if p.is_file()]
    for path in agent_visible:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest not in hidden_only, f"{path} is hidden file {hidden_only.get(digest)}"
    assert not list((exported / "environment").rglob("grader.json"))
    assert not list((exported / "environment").rglob("reference.*"))


def test_published_images_replace_the_build_context(
    sample_source: TaskSource, tmp_path: Path
) -> None:
    exporter = HarborExporter(
        sample_source, tmp_path, sandbox_image="ghcr.io/x/sandbox:1", grader_image="ghcr.io/x/g:1"
    )
    (task_dir,) = exporter.export(tmp_path / "out")
    sandbox = (task_dir / "environment" / "Dockerfile").read_text()
    grader = (task_dir / "tests" / "Dockerfile").read_text()
    assert sandbox.startswith("FROM ghcr.io/x/sandbox:1\n")
    assert "COPY inputs/ /workspace/" in sandbox
    assert grader.startswith("FROM ghcr.io/x/g:1\n")
    assert "COPY hidden/ /tests/hidden/" in grader
    assert not (task_dir / "environment" / "src").exists()


def test_export_refuses_to_overwrite_or_to_build_outside_a_checkout(
    sample_source: TaskSource, tmp_path: Path, exported: Path
) -> None:
    with pytest.raises(HarborExportError, match="already exists"):
        HarborExporter(sample_source, REPO_ROOT).export(exported.parent)
    with pytest.raises(HarborExportError, match="not a frontiercad checkout"):
        HarborExporter(sample_source, tmp_path).export(tmp_path / "elsewhere")


def test_cli_export(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "tasks"
    code = main(
        ["export-harbor", "--source", str(SAMPLES_DIR), "--out", str(out), "--root", str(REPO_ROOT)]
    )
    assert code == 0
    assert (out / SAMPLE_TASK_ID / "task.toml").is_file()
    assert "do not publish" in capsys.readouterr().err
    assert main(["export-harbor", "--source", str(SAMPLES_DIR), "--out", str(out)]) == 1


def test_tool_server_speaks_stdio(tmp_path: Path) -> None:
    """Harbor agents launch the tool server themselves over stdio."""
    (tmp_path / "handles").mkdir()
    transport = StdioTransport(
        command=sys.executable,
        args=[
            "-m",
            "frontiercad.tools.server",
            "--transport",
            "stdio",
            "--workspace",
            str(tmp_path),
            "--handle-dir",
            str(tmp_path / "handles"),
        ],
        env=os.environ | {"FRONTIERCAD_TOOLS": "run_code,measure"},
    )

    async def session() -> tuple[list[str], bool]:
        async with Client(transport) as client:
            names = [tool.name for tool in await client.list_tools()]
            code = "import cadquery as cq\nresult = cq.Workplane('XY').box(1, 2, 3)"
            ran = await client.call_tool_mcp("run_code", {"code": code})
            return names, bool(ran.is_error)

    assert asyncio.run(session()) == (["run_code", "measure"], False)
