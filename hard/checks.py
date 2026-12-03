"""The checks of a hard task, run on one model. Used by ``grade.py`` on this machine, and
copied into a grader container when the checks run on Modal:

    python checks.py step  <candidate.step> <hidden dir> <work dir>
    python checks.py order <out.step> <hidden order dir> <order name> <work dir>

One line is printed per check, then a last line ``REPORT <json>``.

Every check is run even after one has failed. A check that cannot run fails.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import cast

from pydantic import JsonValue

VERIFIER_MODULES = (
    "frontiercad_hard.real_assembly",
    "frontiercad_hard.gearbox",
    "frontiercad_hard.milled",
    "frontiercad_hard.doweled",
)
GIVEN = ("pinion_shaft", "gear_shaft", "machine")  # the order's own parts
PINS_CHECK = "cover_doweled"
REPORT_MARK = "REPORT "

Report = dict[str, dict[str, object]]
Say = Callable[[str], None]


def say(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def load_verifiers(verifiers_dir: Path) -> None:
    """Make the hard tasks' checks known to the benchmark's registry."""
    if str(verifiers_dir) not in sys.path:
        sys.path.insert(0, str(verifiers_dir))
    wanted = [m for m in os.environ.get("FRONTIERCAD_VERIFIER_MODULES", "").split(",") if m]
    wanted += [m for m in VERIFIER_MODULES if m not in wanted]
    os.environ["FRONTIERCAD_VERIFIER_MODULES"] = ",".join(wanted)


def run_checks(step: Path, hidden: Path, checks: list[dict[str, object]], tell: Say) -> Report:
    """Every check on one model."""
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
        tell(f"  {name:22s} {verdict}  {row['seconds']:6.1f} s  {row['details']}")
    return report


def check_model(step: Path, hidden: Path, work: Path, tell: Say = say) -> dict[str, object]:
    """The checks of ``hidden/grader.json`` on one model."""
    checks = json.loads((hidden / "grader.json").read_text())["checks"]
    if (hidden / "pins.json").exists():
        # The older checks do not know a locating pin (a solid that is neither given nor
        # one of their catalogue parts is a custom part to them): they read the model
        # with its pins left out, and the pins are read on the whole model.
        from frontiercad_hard.doweled import without_pins

        bare = work / "assembled_without_pins.step"
        left_out = without_pins(step, hidden / "pins.json", bare)
        tell(f"  {left_out} pin(s) left out for the checks that do not know a pin")
        report = run_checks(bare, hidden, [c for c in checks if c["verifier"] != PINS_CHECK], tell)
        report |= run_checks(step, hidden, [c for c in checks if c["verifier"] == PINS_CHECK], tell)
    else:
        report = run_checks(step, hidden, checks, tell)
    failed = [name for name, row in report.items() if not row["passed"]]
    return {"passed": not failed, "failed": failed, "checks": report}


def assembled(out_step: Path, order_dir: Path, order: str, to: Path) -> Path:
    """The program's parts with the order's shafts and machine part put beside them."""
    import cadquery as cq

    from frontiercad.geometry.model import SolidModel

    shapes: list[cq.Shape] = []
    for path in (out_step, *(order_dir / f"{order}_{name}.step" for name in GIVEN)):
        found = cq.importers.importStep(str(path)).solids().vals()
        shapes += [s for s in found if isinstance(s, cq.Shape)]
    SolidModel.from_cadquery(cq.Compound.makeCompound(shapes)).to_step(to)
    return to


def check_order(
    out_step: Path, hidden: Path, order: str, work: Path, tell: Say = say
) -> dict[str, object]:
    """What a program wrote for one hidden order: assembled with the order's parts, then checked."""
    try:
        step = assembled(out_step, hidden / "order", order, work / "assembled.step")
    except Exception as error:  # nothing written, or not readable as STEP
        return {
            "passed": False,
            "failed": ["no model"],
            "error": f"{type(error).__name__}: {error}",
        }
    return check_model(step, hidden, work, tell)


def main(argv: list[str]) -> int:
    load_verifiers(Path(__file__).resolve().parent / "verifiers")
    if argv[0] == "step":
        result = check_model(Path(argv[1]), Path(argv[2]), Path(argv[3]))
    elif argv[0] == "order":
        result = check_order(Path(argv[1]), Path(argv[2]), argv[3], Path(argv[4]))
    else:
        raise SystemExit(__doc__)
    say(REPORT_MARK + json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
