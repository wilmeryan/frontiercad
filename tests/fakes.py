"""Test doubles shared across the suite."""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import JsonValue, ValidationError

from frontiercad.harness.base import (
    AgentHarness,
    HarnessConfig,
    StopReason,
    TokenUsage,
    Trajectory,
    TrajectoryStep,
)
from frontiercad.sandbox.base import (
    DELIVERABLE_PATH,
    WORKSPACE,
    ExecResult,
    ExecUser,
    SandboxBackend,
)
from frontiercad.tasks.models import Task
from frontiercad.tools.base import ToolContext, ToolError
from frontiercad.tools.registry import build_registry


class ExecCall:
    """One recorded ``exec`` call."""

    def __init__(
        self, command: Sequence[str], user: ExecUser, env: Mapping[str, str], workdir: str | None
    ) -> None:
        self.command = list(command)
        self.user = user
        self.env = dict(env)
        self.workdir = workdir


class FakeSandbox(SandboxBackend):
    """An in-process sandbox backed by a temporary directory.

    ``/workspace`` maps to ``root/workspace``. Tool-client commands are answered by a
    real tool registry, so harnesses can be exercised end to end without Docker.
    Everything that enters the sandbox is recorded for inspection.
    """

    def __init__(self, root: Path, exec_result: ExecResult | None = None) -> None:
        self._root = root
        self._exec_result = exec_result
        self.running = False
        self.starts = 0
        self.stops = 0
        self.copied_in: list[tuple[str, str]] = []
        self.exec_calls: list[ExecCall] = []
        self._allowlist: tuple[str, ...] = ()
        self._generation = 0

    @property
    def workspace(self) -> Path:
        return self._root / f"sandbox-{self._generation}" / "workspace"

    def _host_path(self, sandbox_path: str) -> Path:
        return self._root / f"sandbox-{self._generation}" / sandbox_path.lstrip("/")

    def start(self, task: Task) -> None:
        # Number sandboxes across instances sharing a root, so each one is fresh.
        self._generation = len(list(self._root.glob("sandbox-*"))) + 1
        self.workspace.mkdir(parents=True)
        self._allowlist = task.tool_allowlist
        self.running = True
        self.starts += 1

    def exec(
        self,
        command: Sequence[str],
        *,
        user: ExecUser = ExecUser.TOOLS,
        env: Mapping[str, str] | None = None,
        workdir: str | None = None,
        timeout_s: float | None = None,
    ) -> ExecResult:
        self.exec_calls.append(ExecCall(command, user, env or {}, workdir))
        if self._exec_result is not None:
            return self._exec_result
        if list(command[1:3]) == ["-m", "frontiercad.tools.client"]:
            return ExecResult(exit_code=0, stdout=self._tool_client(list(command[3:])), stderr="")
        return ExecResult(exit_code=127, stdout="", stderr="command not found")

    def copy_in(self, source: Path, destination: str) -> None:
        target = self._host_path(destination)
        target.mkdir(parents=True, exist_ok=True)
        files = sorted(p for p in source.rglob("*") if p.is_file()) if source.is_dir() else [source]
        for path in files:
            relative = path.relative_to(source) if source.is_dir() else Path(path.name)
            self.copied_in.append((str(path), f"{destination}/{relative.as_posix()}"))
            (target / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target / relative)

    def copy_out(self, source: str, destination: Path) -> None:
        path = self._host_path(source)
        if not path.is_file():
            raise FileNotFoundError(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)

    def stop(self) -> None:
        self.running = False
        self.stops += 1

    def all_files(self) -> list[Path]:
        """Every file in every sandbox this fake has created."""
        return sorted(p for p in self._root.rglob("*") if p.is_file())

    def _tool_client(self, arguments: list[str]) -> str:
        context = ToolContext(
            workspace=self.workspace,
            handle_dir=self._host_path("/var/handles"),
            code_timeout_s=60.0,
        )
        registry = build_registry(context, self._allowlist)
        if arguments[0] in ("ping", "list"):
            listed: list[JsonValue] = [
                {"name": t.name, "description": t.description, "input_schema": t.input_schema()}
                for t in registry.tools()
            ]
            return json.dumps({"tools": listed})
        request_file = self._host_path(arguments[arguments.index("--request-file") + 1])
        request = json.loads(request_file.read_text())
        try:
            output = registry.get(request["name"]).invoke(request["arguments"])
        except (ToolError, ValidationError, KeyError) as exc:
            return json.dumps({"is_error": True, "content": [{"type": "text", "text": str(exc)}]})
        content: list[JsonValue] = [{"type": "text", "text": output.model_dump_json()}]
        content.extend(
            {"type": "image", "mime_type": "image/png", "data": "aW1hZ2U="} for _ in output.images()
        )
        return json.dumps({"is_error": False, "content": content})


class ScriptedHarness(AgentHarness):
    """A harness that writes a fixed deliverable (or none) and returns a canned trajectory.

    ``before_run`` hooks let a test raise from inside a rollout.
    """

    def __init__(
        self,
        deliverable: Path | None,
        raises: list[BaseException | None] | None = None,
        text: str = "done",
    ) -> None:
        super().__init__(HarnessConfig(model="scripted-model", effort="low"))
        self._deliverable = deliverable
        self._raises = raises if raises is not None else []
        self._text = text
        self.seeds: list[int] = []
        self.runs = 0
        self.usage = TokenUsage(input_tokens=10, output_tokens=5)

    @property
    def name(self) -> str:
        return "scripted"

    def egress_allowlist(self) -> tuple[str, ...]:
        return ()

    def secret_env_names(self) -> tuple[str, ...]:
        return ("SCRIPTED_SECRET",)

    def run(self, task: Task, sandbox: SandboxBackend) -> Trajectory:
        self.runs += 1
        self.seeds.append(self.seed)
        if self._raises:
            error = self._raises.pop(0)
            if error is not None:
                raise error
        if self._deliverable is not None:
            assert DELIVERABLE_PATH.startswith(WORKSPACE)
            sandbox.copy_in(self._deliverable, f"{WORKSPACE}/out")
        return Trajectory(
            steps=(TrajectoryStep(role="assistant", text=self._text),),
            usage=self.usage,
            turns=1,
            stop_reason=StopReason.COMPLETED,
        )
