"""Grade one deliverable of a hard task with the task's own hidden checks, on this machine.

    uv run python hard/grade.py list
    uv run python hard/grade.py grade <task id> <deliverable> [--out report.json]
                                      [--order K-xxxx ...] [--sandbox modal|docker|none]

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
The checks always run here.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Annotated, cast

import typer
from pydantic import JsonValue

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TASKS = HERE / "tasks"
VERIFIER_MODULES = (
    "frontiercad_hard.real_assembly",
    "frontiercad_hard.gearbox",
    "frontiercad_hard.milled",
    "frontiercad_hard.doweled",
)
# What the range tasks' brief promises a program: see each task's prompt.
PROGRAM_TIME_S = 300
PROGRAM_CPUS, PROGRAM_MEMORY_GB = 2, 4
GIVEN = ("pinion_shaft", "gear_shaft", "machine")  # the order's own parts
DOCKER_IMAGE = "frontiercad-sandbox:0.1.0"
IMAGE_PYTHON = "/opt/venv/bin/python"
PINS_CHECK = "cover_doweled"

Report = dict[str, dict[str, object]]


def say(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def load_verifiers() -> None:
    """Make the hard tasks' checks known to the benchmark's registry."""
    sys.path.insert(0, str(HERE / "verifiers"))
    wanted = [m for m in os.environ.get("FRONTIERCAD_VERIFIER_MODULES", "").split(",") if m]
    wanted += [m for m in VERIFIER_MODULES if m not in wanted]
    os.environ["FRONTIERCAD_VERIFIER_MODULES"] = ",".join(wanted)


def run_checks(step: Path, hidden: Path, checks: list[dict[str, object]]) -> Report:
    """Every check on one model. A check that cannot run fails."""
    from frontiercad.verifiers.registry import default_registry

    registry = default_registry()
    report: Report = {}
    for check in checks:
        name = str(check["name"])
        start = time.time()
        try:
            result = registry.get(str(check["verifier"])).run(
                step, hidden, cast("Mapping[str, JsonValue]", check["params"])
            )
            row: dict[str, object] = {
                "passed": result.passed,
                "details": result.details,
                "measured": result.measured,
            }
        except Exception as error:  # whatever stops a check, the check fails
            row = {"passed": False, "details": f"{type(error).__name__}: {error}", "measured": None}
        row["seconds"] = round(time.time() - start, 1)
        report[name] = row
        verdict = "pass" if row["passed"] else "FAIL"
        say(f"  {name:22s} {verdict}  {row['seconds']:6.1f} s  {row['details']}")
    return report


def grade_step(task: Path, step: Path) -> dict[str, object]:
    checks = json.loads((task / "hidden" / "grader.json").read_text())["checks"]
    report = run_checks(step, task / "hidden", checks)
    failed = [name for name, row in report.items() if not row["passed"]]
    return {"passed": not failed, "failed": failed, "checks": report}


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


def assembled(work: Path, order: str) -> Path:
    """The program's parts with the order's shafts and machine part put beside them."""
    import cadquery as cq

    from frontiercad.geometry.model import SolidModel

    shapes: list[cq.Shape] = []
    for path in (work / "out.step", *(work / f"{order}_{name}.step" for name in GIVEN)):
        found = cq.importers.importStep(str(path)).solids().vals()
        shapes += [s for s in found if isinstance(s, cq.Shape)]
    to = work / "assembled.step"
    SolidModel.from_cadquery(cq.Compound.makeCompound(shapes)).to_step(to)
    return to


def grade_order(task: Path, program: Path, order: str, work: Path, sandbox: str) -> dict:
    hidden = task / "hidden" / "orders" / order
    prepare(task, program, order, work)
    start = time.time()
    output = RUNNERS[sandbox](work, order)
    took = round(time.time() - start)
    say(f"{order}: program ran {took} s ({sandbox})")
    try:
        step = assembled(work, order)
    except Exception as error:  # nothing written, or not readable as STEP
        say(f"  no model: {output[-300:] or error}")
        return {"passed": False, "failed": ["no model"], "program_s": took, "said": output}
    checks = json.loads((hidden / "grader.json").read_text())["checks"]
    if (hidden / "pins.json").exists():
        # The older checks do not know a locating pin (a solid that is neither given nor
        # one of their catalogue parts is a custom part to them): they read the model
        # with its pins left out, and the pins are read on the whole model.
        from frontiercad_hard.doweled import without_pins

        bare = work / "assembled_without_pins.step"
        left_out = without_pins(step, hidden / "pins.json", bare)
        say(f"  {left_out} pin(s) left out for the checks that do not know a pin")
        report = run_checks(bare, hidden, [c for c in checks if c["verifier"] != PINS_CHECK])
        report |= run_checks(step, hidden, [c for c in checks if c["verifier"] == PINS_CHECK])
    else:
        report = run_checks(step, hidden, checks)
    failed = [name for name, row in report.items() if not row["passed"]]
    return {"passed": not failed, "failed": failed, "program_s": took, "checks": report}


def grade_program(task: Path, program: Path, orders: list[str], sandbox: str) -> dict:
    listed = list(json.loads((task / "hidden" / "orders.json").read_text())["hidden"])
    unknown = [o for o in orders if o not in listed]
    if unknown:
        raise SystemExit(f"not a hidden order of this task: {unknown}; it has {listed}")
    work = REPO / "runs" / "hard-grade" / task.name / program.stem
    rows = {o: grade_order(task, program, o, work / o, sandbox) for o in orders or listed}
    failed = [f"{o}: {name}" for o, row in rows.items() for name in row["failed"]]
    return {"passed": not failed, "failed": failed, "orders": rows}


class Sandbox(StrEnum):
    MODAL = "modal"
    DOCKER = "docker"
    NONE = "none"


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
) -> None:
    """Grade one deliverable. Exits 0 if every check passes, 1 if not.

    A STEP file takes about 12 minutes, a program about 10 per hidden order.

    A handed-in program is untrusted code and runs on Modal by default.
    Only the program, catalogue.py and the order's files leave this machine.
    The checks always run here.
    """
    task = TASKS / task_id
    if not (task / "task.json").exists():
        raise typer.BadParameter(f"no task {task_id!r} under {TASKS}; there are {task_ids()}")
    if not deliverable.is_file():
        raise typer.BadParameter(f"no such file: {deliverable}")
    result = grade_one(task_id, deliverable, list(order or []), sandbox.value)
    if out is not None:
        out.write_text(json.dumps(result, indent=1) + "\n")
    raise typer.Exit(0 if result["passed"] else 1)


def grade_one(task_id: str, deliverable: Path, orders: list[str], sandbox: str) -> dict:
    """Grade one deliverable of one task and say the verdict."""
    task = TASKS / task_id
    deliverable = deliverable.resolve()
    load_verifiers()
    if (task / "hidden" / "orders.json").exists():
        result = grade_program(task, deliverable, orders, sandbox)
    else:
        result = grade_step(task, deliverable)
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
            result = grade_one(name, deliverable, [], sandbox.value)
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
