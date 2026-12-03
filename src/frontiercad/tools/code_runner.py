"""Child process of run_code: ``python -m frontiercad.tools.code_runner CODE BREP``.

Executes the code file, takes the object assigned to ``result`` and stores it as a
BREP file. Exit status 0 means a solid was stored.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

from frontiercad.geometry import GeometryError, SolidModel

EXIT_CODE_FAILED = 1
EXIT_NO_RESULT = 2


def main(argv: list[str]) -> int:
    code_file, brep_file = Path(argv[1]), Path(argv[2])
    namespace: dict[str, object] = {"__name__": "__main__"}
    try:
        compiled = compile(code_file.read_text(encoding="utf-8"), "<run_code>", "exec")
        exec(compiled, namespace)  # noqa: S102 - executing agent code is the tool's job
    except BaseException:
        traceback.print_exc()
        return EXIT_CODE_FAILED
    if "result" not in namespace:
        sys.stderr.write("run_code: the code did not assign a variable named `result`\n")
        return EXIT_NO_RESULT
    try:
        model = SolidModel.from_cadquery(namespace["result"])
    except GeometryError as exc:
        sys.stderr.write(f"run_code: `result` is not usable: {exc}\n")
        return EXIT_NO_RESULT
    if model.solid_count == 0:
        sys.stderr.write("run_code: `result` contains no solid\n")
        return EXIT_NO_RESULT
    model.to_brep(brep_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
