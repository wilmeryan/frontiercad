"""The ``frontiercad`` command line."""

from __future__ import annotations

import functools
import os
import re
import signal
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import FrameType, SimpleNamespace
from typing import Annotated

import typer
from pydantic import ValidationError
from typer.core import TyperGroup

from frontiercad import BENCHMARK_VERSION, __version__
from frontiercad.harbor import HarborExporter, HarborExportError
from frontiercad.harness.api import ApiHarness, ApiHarnessConfig
from frontiercad.harness.base import AgentHarness, HarnessConfig
from frontiercad.harness.claude_code import ClaudeCodeHarness
from frontiercad.results.grading import (
    DEFAULT_GRADER_DOCKERFILE,
    DEFAULT_GRADER_IMAGE,
    DockerGradingBackend,
    GradingBackend,
    GradingError,
    ModalGradingBackend,
)
from frontiercad.results.release import ReleaseChecker, load_release
from frontiercad.results.schema import ResultFile
from frontiercad.results.scorer import RunInfo, Scorer, ScoringError
from frontiercad.results.validation import ResultValidator
from frontiercad.runner.records import (
    MANIFEST_NAME,
    Limits,
    Redactor,
    RunManifest,
    RunStore,
    RunStoreError,
)
from frontiercad.runner.runner import Runner
from frontiercad.sandbox.base import ResourceLimits, SandboxBackend, SandboxError
from frontiercad.sandbox.local_docker import DEFAULT_SANDBOX_IMAGE, LocalDockerBackend
from frontiercad.sandbox.modal_backend import (
    DEFAULT_MODAL_APP,
    DEFAULT_SANDBOX_DOCKERFILE,
    ModalBackend,
)
from frontiercad.tasks.sources import BundleSource, TaskSourceError, open_source

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_STOPPED_EARLY = 3
EXIT_INTERRUPTED = 130


class HarnessName(StrEnum):
    CLAUDE_CODE = "claude-code"
    API = "api"


class BackendName(StrEnum):
    DOCKER = "docker"
    MODAL = "modal"


HARNESS_NAMES = tuple(name.value for name in HarnessName)
BACKEND_NAMES = tuple(name.value for name in BackendName)
SECRET_NAME = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)", re.IGNORECASE)


def say(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def complain(line: str) -> None:
    sys.stderr.write(f"frontiercad: {line}\n")


@dataclass(frozen=True)
class Command:
    """One sub-command of the CLI: its name and its one-line help text."""

    name: str
    summary: str


COMMANDS: tuple[Command, ...] = (
    Command("run", "run rollouts of every task in a source and save the deliverables"),
    Command("score", "grade a folder of deliverables and write a result file"),
    Command("validate-results", "check a result file against the schema and its release"),
    Command("verify-bundle", "verify a bundle's checksum and load every task in it"),
    Command("release-check", "recompute what a release file pins and fail on any difference"),
    Command("export-harbor", "write every task of a source as a Harbor task directory"),
)
SUMMARY = {command.name: command.summary for command in COMMANDS}

# Pretty tracebacks print local variables, which here can hold credentials: keep them off.
app = typer.Typer(
    name="frontiercad",
    help=__doc__,
    add_completion=False,
    no_args_is_help=False,
    pretty_exceptions_enable=False,
)


def _print_version(value: bool) -> None:
    if value:
        say(f"frontiercad {__version__}")
        raise typer.Exit


@app.callback()
def _root(
    version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_print_version, is_eager=True, help="show the version and exit"
        ),
    ] = False,
) -> None:
    """The ``frontiercad`` command line."""


def _exits(function: Callable[..., int]) -> Callable[..., None]:
    """Turn a command's return value into the process exit status."""

    @functools.wraps(function)
    def wrapper(*args: object, **kwargs: object) -> None:
        raise typer.Exit(function(*args, **kwargs))

    return wrapper


def _interrupt(signum: int, frame: FrameType | None) -> None:
    raise KeyboardInterrupt


def _default_run_dir(manifest: RunManifest) -> Path:
    parts = [manifest.bundle_name, manifest.harness, manifest.model]
    if manifest.effort is not None:
        parts.append(manifest.effort)
    return Path("runs") / "__".join(re.sub(r"[^A-Za-z0-9._-]+", "-", p) for p in parts)


def _manifest(deliverables: Path) -> RunManifest | None:
    path = deliverables / MANIFEST_NAME
    if not path.is_file():
        return None
    return RunManifest.model_validate_json(path.read_bytes())


IMAGE_HELP = "docker: image tag. modal: registry reference, or a Dockerfile for Modal to build"


@app.command("run", help=SUMMARY["run"], short_help=SUMMARY["run"])
@_exits
def run(
    source: Annotated[Path, typer.Option("--source", help="task directory or bundle")],
    harness_name: Annotated[HarnessName, typer.Option("--harness")],
    model: Annotated[str, typer.Option("--model")],
    n: Annotated[int, typer.Option("--n", help="attempts per task (default 1)")] = 1,
    effort: Annotated[
        str | None, typer.Option("--effort", help="reasoning effort, if the model has one")
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="run seed (default 0)")] = 0,
    out: Annotated[Path | None, typer.Option("--out", help="run directory")] = None,
    max_turns: Annotated[
        int | None, typer.Option("--max-turns", help="override the task limit")
    ] = None,
    backend: Annotated[
        BackendName, typer.Option("--backend", help="where sandboxes run")
    ] = BackendName.DOCKER,
    sandbox_image: Annotated[str | None, typer.Option("--sandbox-image", help=IMAGE_HELP)] = None,
    modal_app: Annotated[str, typer.Option("--modal-app", help="Modal app name")] = (
        DEFAULT_MODAL_APP
    ),
    cpus: Annotated[float, typer.Option("--cpus", help="CPUs per sandbox")] = 2.0,
    memory_gb: Annotated[float, typer.Option("--memory-gb", help="memory per sandbox")] = 2.0,
    wall_clock_s: Annotated[
        int, typer.Option("--wall-clock-s", help="wall-clock limit per sandbox")
    ] = 1800,
) -> int:
    task_source = open_source(source)
    tasks = task_source.tasks()
    if not tasks:
        complain(f"no tasks found in {source}")
        return EXIT_FAILED
    config = HarnessConfig(model=model, effort=effort, max_turns=max_turns)
    harness: AgentHarness
    if harness_name == HarnessName.CLAUDE_CODE:
        harness = ClaudeCodeHarness(config)
    else:
        harness = ApiHarness(ApiHarnessConfig(**config.model_dump()))
    manifest = RunManifest(
        benchmark_version=BENCHMARK_VERSION,
        bundle_name=task_source.name,
        bundle_checksum=task_source.checksum,
        harness=harness.name,
        model=model,
        effort=effort,
        attempts=n,
        seed=seed,
        limits=Limits(
            max_turns=max_turns or max(t.max_turns for t in tasks),
            max_output_tokens=max(t.max_output_tokens for t in tasks),
        ),
    )
    run_dir = out if out is not None else _default_run_dir(manifest)
    secret_names = set(harness.secret_env_names()) | {
        name for name in os.environ if SECRET_NAME.search(name)
    }
    store = RunStore(run_dir, Redactor.from_environment(secret_names, os.environ))
    store.open(manifest)
    resources = ResourceLimits(
        cpus=cpus,
        memory_bytes=int(memory_gb * 1024**3),
        wall_clock_s=wall_clock_s,
    )
    sandbox: SandboxBackend
    if backend == BackendName.MODAL:
        sandbox = ModalBackend(
            image=sandbox_image or DEFAULT_SANDBOX_DOCKERFILE,
            limits=resources,
            egress_allowlist=harness.egress_allowlist(),
            app_name=modal_app,
        )
    else:
        sandbox = LocalDockerBackend(
            image=sandbox_image or DEFAULT_SANDBOX_IMAGE,
            limits=resources,
            egress_allowlist=harness.egress_allowlist(),
        )
    say(f"run directory: {run_dir}")
    runner = Runner(task_source, harness, sandbox, store, attempts=n, seed=seed, report=say)
    # Treat termination like Ctrl-C, so the sandbox is destroyed either way.
    signal.signal(signal.SIGTERM, _interrupt)
    try:
        summary = runner.run()
    except KeyboardInterrupt:
        complain("interrupted; run the same command again to resume")
        return EXIT_INTERRUPTED
    say(f"rollouts completed: {summary.completed}, already recorded: {summary.skipped}")
    if not summary.finished:
        complain(f"stopped early: {summary.stopped_early}")
        complain("nothing was recorded for the unfinished rollout; rerun to resume")
        return EXIT_STOPPED_EARLY
    say(f"deliverables: {store.deliverables_dir}")
    return EXIT_OK


@app.command("score", help=SUMMARY["score"], short_help=SUMMARY["score"])
@_exits
def score(
    source: Annotated[Path, typer.Option("--source", help="task directory or bundle")],
    deliverables: Annotated[
        Path,
        typer.Option("--deliverables", help="folder holding <task-id>/attempt_<k>.step files"),
    ],
    out: Annotated[Path, typer.Option("--out", help="result file to write")],
    model: Annotated[
        str | None, typer.Option("--model", help="model name (default: from manifest.json)")
    ] = None,
    harness: Annotated[
        str | None, typer.Option("--harness", help="harness name (default: from manifest)")
    ] = None,
    effort: Annotated[str | None, typer.Option("--effort")] = None,
    n: Annotated[int | None, typer.Option("--n", help="attempts per task")] = None,
    max_turns: Annotated[int | None, typer.Option("--max-turns")] = None,
    max_output_tokens: Annotated[int | None, typer.Option("--max-output-tokens")] = None,
    backend: Annotated[
        BackendName, typer.Option("--backend", help="where grading runs")
    ] = BackendName.DOCKER,
    grader_image: Annotated[str | None, typer.Option("--grader-image", help=IMAGE_HELP)] = None,
    modal_app: Annotated[str, typer.Option("--modal-app", help="Modal app name")] = (
        DEFAULT_MODAL_APP
    ),
) -> int:
    task_source = open_source(source)
    grading: GradingBackend
    if backend == BackendName.MODAL:
        grading = ModalGradingBackend(grader_image or DEFAULT_GRADER_DOCKERFILE, app_name=modal_app)
    else:
        grading = DockerGradingBackend(grader_image or DEFAULT_GRADER_IMAGE)
    scorer = Scorer(task_source, grading, report=say)
    manifest = _manifest(deliverables)
    if manifest is not None and manifest.bundle_checksum != task_source.checksum:
        complain("the deliverables were produced from a different version of this source")
        return EXIT_FAILED
    model = model or (manifest.model if manifest else None)
    harness = harness or (manifest.harness if manifest else None)
    if model is None or harness is None:
        complain("give --model and --harness (no manifest.json in the deliverables folder)")
        return EXIT_FAILED
    defaults = manifest.limits if manifest else scorer.default_limits()
    info = RunInfo(
        model=model,
        harness=harness,
        effort=effort or (manifest.effort if manifest else None),
        attempts=n or (manifest.attempts if manifest else scorer.discover_attempts(deliverables)),
        limits=Limits(
            max_turns=max_turns or defaults.max_turns,
            max_output_tokens=max_output_tokens or defaults.max_output_tokens,
        ),
    )
    result = scorer.score(deliverables, info)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    say(f"pass@1 = {result.pass_at_1:.3f}, pass@{info.attempts} = {result.pass_at_n:.3f}")
    say(f"result file: {out}")
    return EXIT_OK


@app.command(
    "validate-results", help=SUMMARY["validate-results"], short_help=SUMMARY["validate-results"]
)
@_exits
def validate_results(
    results: Annotated[Path, typer.Argument(help="result file")],
    releases_dir: Annotated[Path, typer.Option("--releases-dir")] = Path("releases"),
) -> int:
    try:
        result = ResultFile.model_validate_json(results.read_bytes())
    except ValidationError as exc:
        complain(f"{results} does not match the result schema:\n{exc}")
        return EXIT_FAILED
    release = load_release(releases_dir, result.benchmark_version)
    problems = ResultValidator(release).validate(result)
    for problem in problems:
        complain(problem)
    if problems:
        return EXIT_FAILED
    say(f"{results}: valid for release {release.version}")
    return EXIT_OK


@app.command("verify-bundle", help=SUMMARY["verify-bundle"], short_help=SUMMARY["verify-bundle"])
@_exits
def verify_bundle(
    bundle_path: Annotated[
        Path, typer.Argument(metavar="BUNDLE", help="bundle directory or tarball")
    ],
) -> int:
    bundle = BundleSource(bundle_path)
    for task_id in bundle.task_ids():
        bundle.load_task(task_id)
        bundle.grader_config(task_id)
    manifest = bundle.manifest
    say(f"bundle {manifest.name} {manifest.version}: {len(bundle.task_ids())} task(s)")
    say(f"checksum {manifest.checksum} verified")
    return EXIT_OK


@app.command("release-check", help=SUMMARY["release-check"], short_help=SUMMARY["release-check"])
@_exits
def release_check(
    version: Annotated[str, typer.Argument(help="release version, for example 0.1.0")],
    releases_dir: Annotated[Path, typer.Option("--releases-dir")] = Path("releases"),
    root: Annotated[Path, typer.Option("--root", help="repository root")] = Path(),
) -> int:
    problems = ReleaseChecker(root).check(load_release(releases_dir, version), version)
    for problem in problems:
        complain(problem)
    if problems:
        return EXIT_FAILED
    say(f"release {version}: scorer digest, prompt hash and bundle checksums match")
    return EXIT_OK


@app.command("export-harbor", help=SUMMARY["export-harbor"], short_help=SUMMARY["export-harbor"])
@_exits
def export_harbor(
    source: Annotated[Path, typer.Option("--source", help="task directory or bundle")],
    out: Annotated[Path, typer.Option("--out", help="folder for the Harbor tasks")],
    root: Annotated[Path, typer.Option("--root", help="repository root")] = Path(),
    sandbox_image: Annotated[
        str | None,
        typer.Option("--sandbox-image", help="published sandbox image to base tasks on"),
    ] = None,
    grader_image: Annotated[
        str | None, typer.Option("--grader-image", help="published grader image to base tasks on")
    ] = None,
    agent_timeout_s: Annotated[int, typer.Option("--agent-timeout-s")] = 1800,
) -> int:
    exporter = HarborExporter(
        open_source(source),
        root,
        sandbox_image=sandbox_image,
        grader_image=grader_image,
        agent_timeout_s=agent_timeout_s,
    )
    for task_dir in exporter.export(out):
        say(f"wrote {task_dir}")
    complain("these directories contain the hidden grading files; do not publish them")
    return EXIT_OK


class Parser:
    """Parses a command line without running it: what each option resolves to."""

    def __init__(self) -> None:
        group = typer.main.get_command(app)
        if not isinstance(group, TyperGroup):  # pragma: no cover
            raise TypeError("the CLI has no sub-commands")
        self._group = group

    def parse_args(self, argv: Sequence[str]) -> SimpleNamespace:
        """The named sub-command's parameters by name, plus ``command``. Exits with
        status 2 on a command line that would be refused."""
        name, rest = (argv[0], list(argv[1:])) if argv else (None, [])
        command = self._group.commands.get(name) if name is not None else None
        if name is None or command is None:
            complain("missing command" if name is None else f"no such command: {name}")
            raise SystemExit(EXIT_USAGE)
        try:
            params: dict[str, object] = dict(command.make_context(name, rest).params)
        except typer.Exit as exc:
            raise SystemExit(exc.exit_code) from exc
        except Exception as exc:
            show = getattr(exc, "show", None)  # Typer's usage errors know how to print themselves
            if show is None:
                raise
            show()
            raise SystemExit(EXIT_USAGE) from exc
        renamed = {"harness_name": "harness", "bundle_path": "bundle"}
        return SimpleNamespace(
            command=name, **{renamed.get(key, key): value for key, value in params.items()}
        )


def build_parser() -> Parser:
    return Parser()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return the exit status: 0 done, 1 failed, 2 refused
    command line, 3 stopped early, 130 interrupted."""
    try:
        app(args=None if argv is None else list(argv))
    except SystemExit as exc:
        return (
            exc.code if isinstance(exc.code, int) else EXIT_OK if exc.code is None else EXIT_FAILED
        )
    except (
        TaskSourceError,
        RunStoreError,
        SandboxError,
        ScoringError,
        HarborExportError,
        GradingError,
        FileNotFoundError,
        ValueError,
    ) as exc:
        complain(str(exc))
        return EXIT_FAILED
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
