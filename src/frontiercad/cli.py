"""The ``frontiercad`` command line."""

from __future__ import annotations

import argparse
import os
import re
import signal
import sys
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from types import FrameType

from pydantic import ValidationError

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
EXIT_STOPPED_EARLY = 3
EXIT_INTERRUPTED = 130

HARNESS_NAMES = ("claude-code", "api")
BACKEND_NAMES = ("docker", "modal")
SECRET_NAME = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)", re.IGNORECASE)


def say(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def complain(line: str) -> None:
    sys.stderr.write(f"frontiercad: {line}\n")


class Command(ABC):
    """One sub-command of the CLI."""

    @property
    @abstractmethod
    def name(self) -> str:
        """The sub-command name."""

    @property
    @abstractmethod
    def summary(self) -> str:
        """One-line help text."""

    @abstractmethod
    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Declare the command's arguments."""

    @abstractmethod
    def execute(self, args: argparse.Namespace) -> int:
        """Run the command and return the process exit status."""


class RunCommand(Command):
    @property
    def name(self) -> str:
        return "run"

    @property
    def summary(self) -> str:
        return "run rollouts of every task in a source and save the deliverables"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--source", type=Path, required=True, help="task directory or bundle")
        parser.add_argument("--harness", choices=HARNESS_NAMES, required=True)
        parser.add_argument("--model", required=True)
        parser.add_argument("--n", type=int, default=1, help="attempts per task (default 1)")
        parser.add_argument("--effort", default=None, help="reasoning effort, if the model has one")
        parser.add_argument("--seed", type=int, default=0, help="run seed (default 0)")
        parser.add_argument("--out", type=Path, default=None, help="run directory")
        parser.add_argument("--max-turns", type=int, default=None, help="override the task limit")
        parser.add_argument(
            "--backend", choices=BACKEND_NAMES, default="docker", help="where sandboxes run"
        )
        parser.add_argument(
            "--sandbox-image",
            default=None,
            help="docker: image tag. modal: registry reference, or a Dockerfile for Modal to build",
        )
        parser.add_argument("--modal-app", default=DEFAULT_MODAL_APP, help="Modal app name")
        parser.add_argument("--cpus", type=float, default=2.0, help="CPUs per sandbox")
        parser.add_argument("--memory-gb", type=float, default=2.0, help="memory per sandbox")
        parser.add_argument(
            "--wall-clock-s", type=int, default=1800, help="wall-clock limit per sandbox"
        )

    def execute(self, args: argparse.Namespace) -> int:
        source = open_source(args.source)
        tasks = source.tasks()
        if not tasks:
            complain(f"no tasks found in {args.source}")
            return EXIT_FAILED
        config = HarnessConfig(model=args.model, effort=args.effort, max_turns=args.max_turns)
        harness: AgentHarness
        if args.harness == "claude-code":
            harness = ClaudeCodeHarness(config)
        else:
            harness = ApiHarness(ApiHarnessConfig(**config.model_dump()))
        manifest = RunManifest(
            benchmark_version=BENCHMARK_VERSION,
            bundle_name=source.name,
            bundle_checksum=source.checksum,
            harness=harness.name,
            model=args.model,
            effort=args.effort,
            attempts=args.n,
            seed=args.seed,
            limits=Limits(
                max_turns=args.max_turns or max(t.max_turns for t in tasks),
                max_output_tokens=max(t.max_output_tokens for t in tasks),
            ),
        )
        run_dir = args.out if args.out is not None else self._default_run_dir(manifest)
        secret_names = set(harness.secret_env_names()) | {
            name for name in os.environ if SECRET_NAME.search(name)
        }
        store = RunStore(run_dir, Redactor.from_environment(secret_names, os.environ))
        store.open(manifest)
        resources = ResourceLimits(
            cpus=args.cpus,
            memory_bytes=int(args.memory_gb * 1024**3),
            wall_clock_s=args.wall_clock_s,
        )
        sandbox: SandboxBackend
        if args.backend == "modal":
            sandbox = ModalBackend(
                image=args.sandbox_image or DEFAULT_SANDBOX_DOCKERFILE,
                limits=resources,
                egress_allowlist=harness.egress_allowlist(),
                app_name=args.modal_app,
            )
        else:
            sandbox = LocalDockerBackend(
                image=args.sandbox_image or DEFAULT_SANDBOX_IMAGE,
                limits=resources,
                egress_allowlist=harness.egress_allowlist(),
            )
        say(f"run directory: {run_dir}")
        runner = Runner(
            source, harness, sandbox, store, attempts=args.n, seed=args.seed, report=say
        )
        # Treat termination like Ctrl-C, so the sandbox is destroyed either way.
        signal.signal(signal.SIGTERM, self._interrupt)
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

    @staticmethod
    def _interrupt(signum: int, frame: FrameType | None) -> None:
        raise KeyboardInterrupt

    @staticmethod
    def _default_run_dir(manifest: RunManifest) -> Path:
        parts = [manifest.bundle_name, manifest.harness, manifest.model]
        if manifest.effort is not None:
            parts.append(manifest.effort)
        return Path("runs") / "__".join(re.sub(r"[^A-Za-z0-9._-]+", "-", p) for p in parts)


class ScoreCommand(Command):
    @property
    def name(self) -> str:
        return "score"

    @property
    def summary(self) -> str:
        return "grade a folder of deliverables and write a result file"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--source", type=Path, required=True, help="task directory or bundle")
        parser.add_argument(
            "--deliverables",
            type=Path,
            required=True,
            help="folder holding <task-id>/attempt_<k>.step files",
        )
        parser.add_argument("--out", type=Path, required=True, help="result file to write")
        parser.add_argument(
            "--model", default=None, help="model name (default: from manifest.json)"
        )
        parser.add_argument("--harness", default=None, help="harness name (default: from manifest)")
        parser.add_argument("--effort", default=None)
        parser.add_argument("--n", type=int, default=None, help="attempts per task")
        parser.add_argument("--max-turns", type=int, default=None)
        parser.add_argument("--max-output-tokens", type=int, default=None)
        parser.add_argument(
            "--backend", choices=BACKEND_NAMES, default="docker", help="where grading runs"
        )
        parser.add_argument(
            "--grader-image",
            default=None,
            help="docker: image tag. modal: registry reference, or a Dockerfile for Modal to build",
        )
        parser.add_argument("--modal-app", default=DEFAULT_MODAL_APP, help="Modal app name")

    def execute(self, args: argparse.Namespace) -> int:
        deliverables: Path = args.deliverables
        out: Path = args.out
        source = open_source(args.source)
        grading: GradingBackend
        if args.backend == "modal":
            grading = ModalGradingBackend(
                args.grader_image or DEFAULT_GRADER_DOCKERFILE, app_name=args.modal_app
            )
        else:
            grading = DockerGradingBackend(args.grader_image or DEFAULT_GRADER_IMAGE)
        scorer = Scorer(source, grading, report=say)
        manifest = self._manifest(deliverables)
        if manifest is not None and manifest.bundle_checksum != source.checksum:
            complain("the deliverables were produced from a different version of this source")
            return EXIT_FAILED
        model = args.model or (manifest.model if manifest else None)
        harness = args.harness or (manifest.harness if manifest else None)
        if model is None or harness is None:
            complain("give --model and --harness (no manifest.json in the deliverables folder)")
            return EXIT_FAILED
        defaults = manifest.limits if manifest else scorer.default_limits()
        info = RunInfo(
            model=model,
            harness=harness,
            effort=args.effort or (manifest.effort if manifest else None),
            attempts=args.n
            or (manifest.attempts if manifest else scorer.discover_attempts(deliverables)),
            limits=Limits(
                max_turns=args.max_turns or defaults.max_turns,
                max_output_tokens=args.max_output_tokens or defaults.max_output_tokens,
            ),
        )
        result = scorer.score(deliverables, info)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
        say(f"pass@1 = {result.pass_at_1:.3f}, pass@{info.attempts} = {result.pass_at_n:.3f}")
        say(f"result file: {out}")
        return EXIT_OK

    @staticmethod
    def _manifest(deliverables: Path) -> RunManifest | None:
        path = deliverables / MANIFEST_NAME
        if not path.is_file():
            return None
        return RunManifest.model_validate_json(path.read_bytes())


class ValidateResultsCommand(Command):
    @property
    def name(self) -> str:
        return "validate-results"

    @property
    def summary(self) -> str:
        return "check a result file against the schema and its release"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("results", type=Path, help="result file")
        parser.add_argument("--releases-dir", type=Path, default=Path("releases"))

    def execute(self, args: argparse.Namespace) -> int:
        results: Path = args.results
        try:
            result = ResultFile.model_validate_json(results.read_bytes())
        except ValidationError as exc:
            complain(f"{results} does not match the result schema:\n{exc}")
            return EXIT_FAILED
        release = load_release(args.releases_dir, result.benchmark_version)
        problems = ResultValidator(release).validate(result)
        for problem in problems:
            complain(problem)
        if problems:
            return EXIT_FAILED
        say(f"{results}: valid for release {release.version}")
        return EXIT_OK


class VerifyBundleCommand(Command):
    @property
    def name(self) -> str:
        return "verify-bundle"

    @property
    def summary(self) -> str:
        return "verify a bundle's checksum and load every task in it"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("bundle", type=Path, help="bundle directory or tarball")

    def execute(self, args: argparse.Namespace) -> int:
        bundle = BundleSource(args.bundle)
        for task_id in bundle.task_ids():
            bundle.load_task(task_id)
            bundle.grader_config(task_id)
        manifest = bundle.manifest
        say(f"bundle {manifest.name} {manifest.version}: {len(bundle.task_ids())} task(s)")
        say(f"checksum {manifest.checksum} verified")
        return EXIT_OK


class ExportHarborCommand(Command):
    @property
    def name(self) -> str:
        return "export-harbor"

    @property
    def summary(self) -> str:
        return "write every task of a source as a Harbor task directory"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--source", type=Path, required=True, help="task directory or bundle")
        parser.add_argument("--out", type=Path, required=True, help="folder for the Harbor tasks")
        parser.add_argument("--root", type=Path, default=Path(), help="repository root")
        parser.add_argument(
            "--sandbox-image", default=None, help="published sandbox image to base tasks on"
        )
        parser.add_argument(
            "--grader-image", default=None, help="published grader image to base tasks on"
        )
        parser.add_argument("--agent-timeout-s", type=int, default=1800)

    def execute(self, args: argparse.Namespace) -> int:
        exporter = HarborExporter(
            open_source(args.source),
            args.root,
            sandbox_image=args.sandbox_image,
            grader_image=args.grader_image,
            agent_timeout_s=args.agent_timeout_s,
        )
        for task_dir in exporter.export(args.out):
            say(f"wrote {task_dir}")
        complain("these directories contain the hidden grading files; do not publish them")
        return EXIT_OK


class ReleaseCheckCommand(Command):
    @property
    def name(self) -> str:
        return "release-check"

    @property
    def summary(self) -> str:
        return "recompute what a release file pins and fail on any difference"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("version", help="release version, for example 0.1.0")
        parser.add_argument("--releases-dir", type=Path, default=Path("releases"))
        parser.add_argument("--root", type=Path, default=Path(), help="repository root")

    def execute(self, args: argparse.Namespace) -> int:
        version: str = args.version
        problems = ReleaseChecker(args.root).check(
            load_release(args.releases_dir, version), version
        )
        for problem in problems:
            complain(problem)
        if problems:
            return EXIT_FAILED
        say(f"release {version}: scorer digest, prompt hash and bundle checksums match")
        return EXIT_OK


COMMANDS: tuple[Command, ...] = (
    RunCommand(),
    ScoreCommand(),
    ValidateResultsCommand(),
    VerifyBundleCommand(),
    ReleaseCheckCommand(),
    ExportHarborCommand(),
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="frontiercad", description=__doc__)
    parser.add_argument("--version", action="version", version=f"frontiercad {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in COMMANDS:
        sub = subparsers.add_parser(command.name, help=command.summary, description=command.summary)
        command.configure(sub)
        sub.set_defaults(handler=command)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    command: Command = args.handler
    try:
        return command.execute(args)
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


if __name__ == "__main__":
    raise SystemExit(main())
