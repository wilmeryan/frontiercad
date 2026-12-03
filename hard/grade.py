"""Grade one deliverable of a hard task with the task's own hidden checks.

    uv run python hard/grade.py list
    uv run python hard/grade.py grade <task id> <deliverable> [--out report.json]
                                      [--order K-xxxx ...] [--sandbox modal|docker|none]
                                      [--checks local|modal]
    uv run python hard/grade.py score <run dir> [--sandbox ...] [--checks ...]

``grade`` may be left out: ``hard/grade.py <task id> <deliverable>`` does the same.

Two kinds of task, told apart by what the task folder holds:

* a STEP file is handed in (the two actuator tasks): every check of
  ``hard/tasks/<id>/hidden/grader.json`` is run on it;
* a program is handed in (the three reducer range tasks): for each hidden order the
  program is run as the brief says (a fresh folder holding it as ``program.py``,
  ``catalogue.py`` and the order's files; ``python program.py <order>.json out.step``),
  the order's shafts and machine part are put beside what it wrote, and the checks of
  ``hard/tasks/<id>/hidden/orders/<order>/grader.json`` are run on the result.

Unlike the benchmark's grader, every check is run even after one has failed, so that a
report shows all that is wrong with a deliverable. A deliverable passes when every check
passes (at every hidden order, for a program).

``--sandbox`` says where a handed-in program is run. ``modal`` (the default) runs it in
the sandbox image on Modal without network; only the program, ``catalogue.py`` and the
order's files leave this machine. ``docker`` runs it in the local sandbox image
(``make images``). ``none`` runs it on this machine with this interpreter: that is
UNTRUSTED CODE running with your rights, so use it only for a program you wrote.

``--checks`` says where the checks run. ``local`` (the default) runs them here: about 12
minutes and 1 GB for a model. ``modal`` runs them in the grader image on Modal without
network, one container per model, the hidden orders of a program side by side; the
candidate, the task's hidden files and ``hard/verifiers`` are copied there.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import checks as hard_checks
import typer

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TASKS = HERE / "tasks"
# What the range tasks' brief promises a program: see each task's prompt.
PROGRAM_TIME_S = 300
PROGRAM_CPUS, PROGRAM_MEMORY_GB = 2, 4
DOCKER_IMAGE = "frontiercad-sandbox:0.1.0"
IMAGE_PYTHON = "/opt/venv/bin/python"
# The checks on Modal: one grader container per model. A model takes about 12 minutes on
# one core here or there (the checks use one core); the limit leaves room for a slow one.
CHECKS_TIME_S = 3600
CHECKS_CPUS, CHECKS_MEMORY_GB = 2, 4
GRADER_UID = 1000
JOB = "/grading"

Say = Callable[[str], None]


say = hard_checks.say


def load_verifiers() -> None:
    hard_checks.load_verifiers(HERE / "verifiers")


def checks_on_modal(
    mode: str, candidate: Path, hidden: Path, order: str | None, tell: Say
) -> dict[str, object]:
    """Run ``checks.py`` on one model in a grader container on Modal, without network."""
    import modal

    from frontiercad.results.grading import DEFAULT_GRADER_DOCKERFILE
    from frontiercad.sandbox.modal_backend import DEFAULT_MODAL_APP, drop_privileges, modal_image

    files = {f"{JOB}/checks.py": HERE / "checks.py", f"{JOB}/candidate.step": candidate}
    package = HERE / "verifiers" / "frontiercad_hard"
    files |= {f"{JOB}/verifiers/frontiercad_hard/{p.name}": p for p in package.glob("*.py")}
    files |= {
        f"{JOB}/hidden/{p.relative_to(hidden).as_posix()}": p
        for p in hidden.rglob("*")
        if p.is_file()
    }
    app = modal.App.lookup(DEFAULT_MODAL_APP, create_if_missing=True)
    sandbox = modal.Sandbox.create(
        "sleep",
        "infinity",
        app=app,
        image=modal_image(str(REPO / DEFAULT_GRADER_DOCKERFILE), context_dir=REPO),
        timeout=CHECKS_TIME_S + 300,
        cpu=CHECKS_CPUS,
        memory=CHECKS_MEMORY_GB * 1024,
        block_network=True,
    )
    result: dict[str, object] | None = None
    try:
        for target, path in files.items():
            sandbox.filesystem.make_directory(target.rsplit("/", 1)[0], create_parents=True)
            sandbox.filesystem.write_bytes(path.read_bytes(), target)
        owner = f"{GRADER_UID}:{GRADER_UID}"
        sandbox.exec("install", "-d", "-o", str(GRADER_UID), f"{JOB}/work").wait()
        sandbox.exec("chown", "-R", owner, f"{JOB}/hidden", f"{JOB}/candidate.step").wait()
        command = [IMAGE_PYTHON, f"{JOB}/checks.py", mode, f"{JOB}/candidate.step", f"{JOB}/hidden"]
        command += [*([order] if order else []), f"{JOB}/work"]
        process = sandbox.exec(
            *drop_privileges("grader", GRADER_UID, command), timeout=CHECKS_TIME_S
        )
        for line in process.stdout:
            for part in line.splitlines():
                if part.startswith(hard_checks.REPORT_MARK):
                    result = json.loads(part[len(hard_checks.REPORT_MARK) :])
                elif part.strip():
                    tell(part)
        errors = process.stderr.read()
        process.wait()
    finally:
        sandbox.terminate()
    if result is None:
        raise SystemExit(f"the checks on Modal did not finish: {errors[-800:]}")
    return result


def grade_step(task: Path, step: Path, where: str) -> dict[str, object]:
    if where == "modal":
        return checks_on_modal("step", step, task / "hidden", None, say)
    work = REPO / "runs" / "hard-grade" / task.name / step.stem
    work.mkdir(parents=True, exist_ok=True)
    return hard_checks.check_model(step, task / "hidden", work)


def prepare(task: Path, program: Path, order: str, work: Path) -> None:
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    shutil.copy(task / "inputs" / "catalogue.py", work / "catalogue.py")
    shutil.copy(program, work / "program.py")
    for path in (task / "hidden" / "orders" / order / "order").iterdir():
        shutil.copy(path, work / path.name)


def said(out: str, err: str) -> str:
    return "\n".join(line for line in (out + err).splitlines() if "Warning" not in line)[-2000:]


def run_on_modal(work: Path, order: str) -> str:
    import modal

    from frontiercad.sandbox.modal_backend import (
        DEFAULT_MODAL_APP,
        DEFAULT_SANDBOX_DOCKERFILE,
        modal_image,
    )

    app = modal.App.lookup(DEFAULT_MODAL_APP, create_if_missing=True)
    image = modal_image(str(REPO / DEFAULT_SANDBOX_DOCKERFILE), context_dir=REPO)
    sandbox = modal.Sandbox.create(
        "sleep",
        "infinity",
        app=app,
        image=image,
        timeout=PROGRAM_TIME_S + 300,
        cpu=PROGRAM_CPUS,
        memory=PROGRAM_MEMORY_GB * 1024,
        block_network=True,
    )
    job = "/job"
    try:
        sandbox.filesystem.make_directory(job, create_parents=True)
        for path in work.iterdir():
            sandbox.filesystem.write_bytes(path.read_bytes(), f"{job}/{path.name}")
        process = sandbox.exec(
            "timeout",
            "--signal=KILL",
            str(PROGRAM_TIME_S),
            IMAGE_PYTHON,
            "program.py",
            f"{order}.json",
            "out.step",
            workdir=job,
            timeout=PROGRAM_TIME_S + 30,
        )
        out, err = process.stdout.read(), process.stderr.read()
        if process.wait() in (137, -1):
            return f"stopped after {PROGRAM_TIME_S} s"
        with contextlib.suppress(Exception):  # the program wrote nothing
            (work / "out.step").write_bytes(sandbox.filesystem.read_bytes(f"{job}/out.step"))
        return said(out, err)
    finally:
        sandbox.terminate()


def run_in_docker(work: Path, order: str) -> str:
    name = f"frontiercad-hard-{order}-{int(time.time() * 1000) % 10**9}"
    command = [
        "docker", "run", "--rm", "--name", name, "--network", "none",
        "--cpus", str(PROGRAM_CPUS), "--memory", f"{PROGRAM_MEMORY_GB}g",
        "-v", f"{work.resolve()}:/job", "-w", "/job", "--entrypoint", IMAGE_PYTHON,
        DOCKER_IMAGE, "program.py", f"{order}.json", "out.step",
    ]  # fmt: skip
    try:
        done = subprocess.run(  # noqa: S603
            command, capture_output=True, text=True, timeout=PROGRAM_TIME_S, check=False
        )
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True, check=False)  # noqa: S603, S607
        return f"stopped after {PROGRAM_TIME_S} s"
    return said(done.stdout, done.stderr)


def run_on_host(work: Path, order: str) -> str:
    command = [sys.executable, "program.py", f"{order}.json", "out.step"]
    try:
        done = subprocess.run(  # noqa: S603
            command, cwd=work, capture_output=True, text=True, timeout=PROGRAM_TIME_S, check=False
        )
    except subprocess.TimeoutExpired:
        return f"stopped after {PROGRAM_TIME_S} s"
    return said(done.stdout, done.stderr)


RUNNERS = {"modal": run_on_modal, "docker": run_in_docker, "none": run_on_host}


def grade_order(
    task: Path, program: Path, order: str, work: Path, sandbox: str, where: str, tell: Say
) -> dict:
    hidden = task / "hidden" / "orders" / order
    prepare(task, program, order, work)
    start = time.time()
    output = RUNNERS[sandbox](work, order)
    took = round(time.time() - start)
    tell(f"{order}: program ran {took} s ({sandbox})")
    out = work / "out.step"
    if not out.exists():
        tell(f"  no model: {output[-300:]}")
        return {"passed": False, "failed": ["no model"], "program_s": took, "said": output}
    if where == "modal":
        result = checks_on_modal("order", out, hidden, order, tell)
    else:
        result = hard_checks.check_order(out, hidden, order, work, tell)
    if "checks" not in result:  # what it wrote cannot be read as STEP
        tell(f"  no model: {result.get('error', '')}")
        return {"passed": False, "failed": ["no model"], "program_s": took, "said": output}
    return {
        "passed": result["passed"],
        "failed": result["failed"],
        "program_s": took,
        "checks": result["checks"],
    }


def grade_program(task: Path, program: Path, orders: list[str], sandbox: str, where: str) -> dict:
    listed = list(json.loads((task / "hidden" / "orders.json").read_text())["hidden"])
    unknown = [o for o in orders if o not in listed]
    if unknown:
        raise SystemExit(f"not a hidden order of this task: {unknown}; it has {listed}")
    work = REPO / "runs" / "hard-grade" / task.name / program.stem
    todo = orders or listed

    def one(order: str, tell: Say) -> dict:
        return grade_order(task, program, order, work / order, sandbox, where, tell)

    if where == "modal" and len(todo) > 1:
        # One container per order, side by side; each line says which order it is about.
        with ThreadPoolExecutor(max_workers=len(todo)) as pool:
            jobs = {o: pool.submit(one, o, lambda text, o=o: say(f"[{o}] {text}")) for o in todo}
            rows = {o: job.result() for o, job in jobs.items()}
    else:
        rows = {o: one(o, say) for o in todo}
    failed = [f"{o}: {name}" for o, row in rows.items() for name in row["failed"]]
    return {"passed": not failed, "failed": failed, "orders": rows}


class Sandbox(StrEnum):
    MODAL = "modal"
    DOCKER = "docker"
    NONE = "none"


class Checks(StrEnum):
    LOCAL = "local"
    MODAL = "modal"


CHECKS_HELP = "where the checks run: on this machine, or in the grader image on Modal"


# One line on each task, for ``list``; a task folder without a line here is still listed.
ABOUT = {
    "actuator-motor-swap-made-plain": (
        "change order on a belt-drive actuator: a larger motor, two rods, a cable clip"
    ),
    "actuator-motor-swap-cable": "the same order with the cable clipped down by three clips",
    "reducer-range-plain": "a program that designs a reducer housing for any order in a range",
    "reducer-range-milled": "the range task with the shop's milling stated and checked",
    "reducer-range-doweled": "the milled range task with the cover located by two dowel pins",
}
DEMO = HERE / "demo"
DEMO_KINDS = (".step", ".py")
COMMAND_NAMES = ("grade", "list", "score")

app = typer.Typer(
    name="hard/grade.py",
    help="Grade what was handed in for one of the hard tasks, with the task's own hidden checks.",
    add_completion=False,
    pretty_exceptions_enable=False,
)


def task_ids() -> list[str]:
    return sorted(p.name for p in TASKS.iterdir() if (p / "task.json").exists())


@app.command("list")
def list_tasks() -> None:
    """List the hard tasks, what each asks to be handed in, and the demo deliverables."""
    for name in task_ids():
        program = (TASKS / name / "hidden" / "orders.json").exists()
        if program:
            orders = list(
                json.loads((TASKS / name / "hidden" / "orders.json").read_text())["hidden"]
            )
            handed = f"a program, graded at {len(orders)} hidden orders ({', '.join(orders)})"
        else:
            handed = "one STEP file"
        say(name)
        say(f"    {ABOUT.get(name, '')}".rstrip())
        say(f"    hand in: {handed}")
        demos = sorted(p for p in (DEMO / name).glob("*") if p.suffix in DEMO_KINDS)
        for demo in demos:
            say(f"    demo:    {demo.relative_to(REPO)}")


@app.command("grade")
def grade(
    task_id: Annotated[
        str, typer.Argument(metavar="TASK", help="task id: a folder under hard/tasks")
    ],
    deliverable: Annotated[Path, typer.Argument(help="the STEP file or the program handed in")],
    out: Annotated[Path | None, typer.Option("--out", help="write the report here as JSON")] = None,
    order: Annotated[
        list[str] | None,
        typer.Option("--order", help="program tasks: only this hidden order (may be repeated)"),
    ] = None,
    sandbox: Annotated[
        Sandbox,
        typer.Option(
            "--sandbox",
            help="program tasks: where the handed-in program runs "
            "(none: on this machine, untrusted)",
        ),
    ] = Sandbox.MODAL,
    checks: Annotated[Checks, typer.Option("--checks", help=CHECKS_HELP)] = Checks.LOCAL,
) -> None:
    """Grade one deliverable. Exits 0 if every check passes, 1 if not.

    With the checks here, a STEP file takes about 12 minutes and a program about 10 per
    hidden order. With --checks modal they run in the grader image on Modal, the hidden
    orders of a program side by side.

    A handed-in program is untrusted code and runs on Modal by default.
    Only the program, catalogue.py and the order's files leave this machine.
    """
    task = TASKS / task_id
    if not (task / "task.json").exists():
        raise typer.BadParameter(f"no task {task_id!r} under {TASKS}; there are {task_ids()}")
    if not deliverable.is_file():
        raise typer.BadParameter(f"no such file: {deliverable}")
    result = grade_one(task_id, deliverable, list(order or []), sandbox.value, checks.value)
    if out is not None:
        out.write_text(json.dumps(result, indent=1) + "\n")
    raise typer.Exit(0 if result["passed"] else 1)


def grade_one(
    task_id: str, deliverable: Path, orders: list[str], sandbox: str, where: str = "local"
) -> dict:
    """Grade one deliverable of one task and say the verdict."""
    task = TASKS / task_id
    deliverable = deliverable.resolve()
    load_verifiers()
    if (task / "hidden" / "orders.json").exists():
        result = grade_program(task, deliverable, orders, sandbox, where)
    else:
        result = grade_step(task, deliverable, where)
    result = {"task": task_id, "deliverable": deliverable.name, **result}
    say(f"{task_id}: {'PASS' if result['passed'] else 'FAIL'} {result['failed'] or ''}")
    return result


@app.command("score")
def score(
    run_dir: Annotated[
        Path,
        typer.Argument(help="a run directory written by `frontiercad run --source hard/tasks`"),
    ],
    sandbox: Annotated[
        Sandbox, typer.Option("--sandbox", help="program tasks: where a handed-in program runs")
    ] = Sandbox.MODAL,
    checks: Annotated[Checks, typer.Option("--checks", help=CHECKS_HELP)] = Checks.LOCAL,
) -> None:
    """Grade everything a run handed in for the hard tasks.

    Reads <run dir>/deliverables/<task>/attempt_<k>.step or .py, writes one report per
    attempt to <run dir>/hard-reports/, and prints passed attempts per task. An attempt
    that handed in nothing has no file and counts as failed; it is not listed here.
    Exits 0 if every attempt found passes, 1 if not.
    """
    found = sorted(
        p
        for name in task_ids()
        for p in (run_dir / "deliverables" / name).glob("attempt_*")
        if p.suffix in DEMO_KINDS
    )
    if not found:
        raise typer.BadParameter(f"no deliverables of a hard task under {run_dir / 'deliverables'}")
    reports = run_dir / "hard-reports"
    reports.mkdir(exist_ok=True)
    passed: dict[str, list[bool]] = {}
    for deliverable in found:
        name = deliverable.parent.name
        target = reports / f"{name}__{deliverable.stem}.json"
        if target.exists():  # a rerun picks up where it stopped
            result = json.loads(target.read_text())
        else:
            result = grade_one(name, deliverable, [], sandbox.value, checks.value)
            target.write_text(json.dumps(result, indent=1) + "\n")
        passed.setdefault(name, []).append(bool(result["passed"]))
    for name, verdicts in passed.items():
        say(f"{name}: {sum(verdicts)} of {len(verdicts)} handed-in attempts pass")
    raise typer.Exit(0 if all(all(v) for v in passed.values()) else 1)


def main(argv: list[str] | None = None) -> int:
    """``grade`` is the default command: a first word that is not a command is a task id."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] not in COMMAND_NAMES and not args[0].startswith("-"):
        args.insert(0, "grade")
    try:
        app(args=args, prog_name="hard/grade.py")
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 0 if exc.code is None else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
