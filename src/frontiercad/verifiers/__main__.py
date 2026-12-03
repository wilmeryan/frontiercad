"""In-container grading entry point: ``python -m frontiercad.verifiers``.

Reads a grader config, grades one candidate and prints the GradeReport as JSON on
the last line of stdout. This is what the grader image runs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from frontiercad.tasks.models import GraderConfig
from frontiercad.verifiers.grader import Grader


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m frontiercad.verifiers")
    parser.add_argument("--config", type=Path, required=True, help="grader config JSON")
    parser.add_argument("--candidate", type=Path, required=True, help="candidate STEP file")
    parser.add_argument("--hidden", type=Path, required=True, help="hidden task directory")
    args = parser.parse_args(argv)
    config_path: Path = args.config
    candidate: Path = args.candidate
    hidden: Path = args.hidden

    config = GraderConfig.model_validate_json(config_path.read_bytes())
    report = Grader().grade(config, candidate, hidden)
    sys.stdout.write(report.model_dump_json() + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
