"""Export tasks as Harbor task directories (https://harborframework.com).

Each exported task is self-contained::

    <task-id>/
        instruction.md          what the agent is told
        task.toml               limits, the tool server, a separate no-network verifier
        environment/            build context of the agent image; holds the input files
        tests/                  build context of the grader image; holds the hidden files
        solution/               the reference solution, for Harbor's oracle agent

Harbor uploads ``solution/`` only for its oracle agent and builds ``tests/`` into a
separate verifier image, so nothing hidden reaches the agent's container. The
exported directory as a whole does contain the hidden files: treat it like a bundle.

A Harbor run is a different condition from ``frontiercad run``: Harbor agents have a
shell in the sandbox, where the frontiercad harnesses work through the tools alone.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from frontiercad import BENCHMARK_VERSION
from frontiercad.sandbox.base import DELIVERABLE_PATH, IMAGE_PYTHON, WORKSPACE, ExecUser
from frontiercad.tasks.models import Task
from frontiercad.tasks.sources import TaskSource
from frontiercad.verifiers.digest import scorer_digest

MCP_SERVER_NAME = "frontiercad"
REFERENCE_FILE = "reference.py"
# What the two Dockerfiles copy from the repository root.
BUILD_CONTEXT = ("pyproject.toml", "uv.lock", "docker/apt-snapshot.sh", "docker/verify_image.py")

INSTRUCTION_TEMPLATE = """\
You are a mechanical engineer designing a part in CAD.

{prompt}

How to work:
- Model the part with CadQuery (Python). All lengths are millimetres. CadQuery is \
installed in the interpreter `{python}`.
- The task's input files are in `{workspace}`.
- The `{server}` MCP server offers tools to run CadQuery code, measure and render the \
result, check it against other parts for interference, and export it.
- Hand in by writing your final part as a STEP file to `{deliverable}`. Only that file \
is graded; a part that is never written there scores zero.
"""

SANDBOX_LAYER = """
# --- Harbor task layer: the task's input files ---
USER root
COPY inputs/ {workspace}/
RUN chown -R {user}:{user} {workspace}
USER {user}
"""

GRADER_LAYER = """
# --- Harbor task layer: the grader config, hidden files and test script ---
USER root
COPY test.sh grader.json /tests/
COPY hidden/ /tests/hidden/
RUN chmod 755 /tests/test.sh
USER grader
"""

TEST_SCRIPT = f"""\
#!/bin/bash
# Grades the deliverable, which Harbor re-creates here at the path the agent wrote it
# to. A verifier error writes no reward, so Harbor reports the trial as errored
# instead of as a failed attempt.
set -u
mkdir -p /logs/verifier
{IMAGE_PYTHON} -m frontiercad.verifiers \\
    --config /tests/grader.json \\
    --candidate {DELIVERABLE_PATH} \\
    --hidden /tests/hidden > /logs/verifier/report.json
{IMAGE_PYTHON} - <<'PY'
import json
from pathlib import Path

report = json.loads(Path("/logs/verifier/report.json").read_text().strip().splitlines()[-1])
if report["score"] is None:
    raise SystemExit(f"verifier error in: {{report['verifier_errors']}}")
Path("/logs/verifier/reward.json").write_text(json.dumps({{"reward": report["score"]}}))
PY
"""

SOLVE_SCRIPT = f"""\
#!/bin/bash
set -eu
{IMAGE_PYTHON} - <<'PY'
import runpy
from pathlib import Path

from frontiercad.geometry import SolidModel

target = Path("{DELIVERABLE_PATH}")
target.parent.mkdir(parents=True, exist_ok=True)
SolidModel.from_cadquery(runpy.run_path("/solution/{REFERENCE_FILE}")["result"]).to_step(target)
PY
"""


class HarborExportError(Exception):
    """A task could not be exported."""


class HarborExporter:
    """Writes the tasks of a source as Harbor task directories.

    By default each task carries the build context of both images, taken from
    ``repo_root``, so Harbor can build them with no registry. Pass ``sandbox_image``
    and ``grader_image`` to base the task on published images instead.
    """

    def __init__(
        self,
        source: TaskSource,
        repo_root: Path,
        sandbox_image: str | None = None,
        grader_image: str | None = None,
        agent_timeout_s: int = 1800,
    ) -> None:
        self._source = source
        self._root = repo_root
        self._sandbox_image = sandbox_image
        self._grader_image = grader_image
        self._agent_timeout_s = agent_timeout_s

    def export(self, out_dir: Path) -> list[Path]:
        """Export every task of the source; returns the task directories written."""
        return [self.export_task(task, out_dir / task.id) for task in self._source.tasks()]

    def export_task(self, task: Task, task_dir: Path) -> Path:
        if task_dir.exists():
            raise HarborExportError(f"{task_dir} already exists; remove it or choose another --out")
        if task.analysis_runs is not None:
            raise HarborExportError(f"{task.id} uses the analyse tool, which Harbor tasks lack")
        environment, tests = task_dir / "environment", task_dir / "tests"
        (task_dir / "instruction.md").parent.mkdir(parents=True)
        (task_dir / "instruction.md").write_text(self.instruction(task), encoding="utf-8")
        (task_dir / "task.toml").write_text(self.task_toml(task), encoding="utf-8")

        with self._source.inputs(task.id) as inputs:
            shutil.copytree(inputs, environment / "inputs")
        sandbox_layer = SANDBOX_LAYER.format(workspace=WORKSPACE, user=ExecUser.TOOLS.value)
        self._write_dockerfile(environment, "sandbox", self._sandbox_image, sandbox_layer)

        with self._source.hidden(task.id) as hidden:
            shutil.copytree(hidden, tests / "hidden")
        config = self._source.grader_config(task.id)
        (tests / "grader.json").write_text(config.model_dump_json(indent=2), encoding="utf-8")
        (tests / "test.sh").write_text(TEST_SCRIPT, encoding="utf-8")
        self._write_dockerfile(tests, "grader", self._grader_image, GRADER_LAYER)

        reference = tests / "hidden" / REFERENCE_FILE
        if reference.is_file():
            solution = task_dir / "solution"
            solution.mkdir()
            shutil.copy(reference, solution / REFERENCE_FILE)
            (solution / "solve.sh").write_text(SOLVE_SCRIPT, encoding="utf-8")
        return task_dir

    @staticmethod
    def instruction(task: Task) -> str:
        return INSTRUCTION_TEMPLATE.format(
            prompt=task.prompt.strip(),
            python=IMAGE_PYTHON,
            workspace=WORKSPACE,
            server=MCP_SERVER_NAME,
            deliverable=DELIVERABLE_PATH,
        )

    def task_toml(self, task: Task) -> str:
        """The Harbor task config. Strings are written as JSON, which TOML accepts."""
        q = json.dumps
        server_args = ["-m", "frontiercad.tools.server", "--transport", "stdio"]
        return f"""\
schema_version = "1.4"
artifacts = [{q(DELIVERABLE_PATH)}]

[task]
name = {q(f"frontiercad/{task.id}")}
description = {q(f"FrontierCAD {task.family} task ({task.difficulty.value})")}

[metadata]
canary = {q(task.canary)}
benchmark_version = {q(BENCHMARK_VERSION)}
bundle_name = {q(self._source.name)}
bundle_checksum = {q(self._source.checksum)}
scorer_digest = {q(scorer_digest())}
family = {q(task.family)}
difficulty = {q(task.difficulty.value)}
tags = {q(list(task.tags))}
dataset = {q(task.dataset.name if task.dataset else "")}

[agent]
timeout_sec = {self._agent_timeout_s}
user = {q(ExecUser.TOOLS.value)}

[environment]
build_timeout_sec = 1800
cpus = 2
memory_mb = 2048
storage_mb = 10240

[environment.env]
FRONTIERCAD_TOOLS = {q(",".join(task.tool_allowlist))}

[[environment.mcp_servers]]
name = {q(MCP_SERVER_NAME)}
transport = "stdio"
command = {q(IMAGE_PYTHON)}
args = {q(server_args)}

# Grading runs in its own container, built from tests/, with no network.
[verifier]
timeout_sec = 600
environment_mode = "separate"

[verifier.environment]
build_timeout_sec = 1800
cpus = 2
memory_mb = 2048
storage_mb = 10240
network_mode = "no-network"
"""

    def _write_dockerfile(self, context: Path, kind: str, image: str | None, layer: str) -> None:
        """Write ``context/Dockerfile``: our image (built here, or pulled) plus the task layer."""
        if image is not None:
            base = f"FROM {image}\n"
        else:
            dockerfile = f"docker/{kind}.Dockerfile"
            needed = (*BUILD_CONTEXT, dockerfile, "src/frontiercad")
            missing = [name for name in needed if not (self._root / name).exists()]
            if missing:
                raise HarborExportError(
                    f"{self._root.resolve()} is not a frontiercad checkout (missing "
                    f"{missing[0]}); run from the repository root or pass --{kind}-image"
                )
            base = (self._root / dockerfile).read_text(encoding="utf-8")
            for name in BUILD_CONTEXT:
                (context / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(self._root / name, context / name)
            shutil.copytree(
                self._root / "src" / "frontiercad",
                context / "src" / "frontiercad",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
        (context / "Dockerfile").write_text(base + layer, encoding="utf-8")
