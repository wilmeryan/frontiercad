"""run_code: execute CadQuery Python in a limited subprocess."""

from __future__ import annotations

import contextlib
import hashlib
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from pydantic import Field

from frontiercad.tools.base import Tool, ToolInput, ToolOutput

MAX_STREAM_CHARS = 20_000
POLL_INTERVAL_S = 0.05
# Variables the executed code may see. Credentials never reach it.
PASSTHROUGH_ENV = ("PATH", "LANG", "LC_ALL", "HOME", "TMPDIR")


class RunCodeInput(ToolInput):
    code: str = Field(
        min_length=1,
        description=(
            "Python source to execute. `cadquery` is importable (conventionally "
            "`import cadquery as cq`). Assign the final solid to a variable named `result`."
        ),
    )


class RunCodeOutput(ToolOutput):
    ok: bool = Field(description="True if the code ran and produced a solid.")
    handle: str | None = Field(
        description="Handle to the solid assigned to `result`; pass it to the other tools."
    )
    stdout: str
    stderr: str
    timed_out: bool = False
    memory_exceeded: bool = False
    error: str | None = None


class RunCode(Tool[RunCodeInput, RunCodeOutput]):
    """Runs agent code in a fresh interpreter under a wall-clock limit and a memory cap.

    The memory cap is enforced on resident memory by a supervisor loop. An address-
    space rlimit is not used: OpenCASCADE reserves far more address space than it
    touches and can deadlock when a reservation is refused.
    """

    @property
    def name(self) -> str:
        return "run_code"

    @property
    def description(self) -> str:
        seconds = int(self.context.code_timeout_s)
        return (
            "Execute CadQuery Python code. The code runs in a fresh interpreter with "
            f"/workspace as the working directory, a {seconds} s wall-clock limit and a "
            "memory cap. Assign the final solid (a cadquery Workplane or Shape) to "
            "`result`. Returns stdout, stderr and a handle to the solid for use with "
            "render, measure, check_interference and export_step."
        )

    @property
    def input_model(self) -> type[RunCodeInput]:
        return RunCodeInput

    def run(self, args: RunCodeInput) -> RunCodeOutput:
        handle = "s-" + hashlib.sha256(args.code.encode("utf-8")).hexdigest()[:12]
        brep_path = self.context.handles.path_for(handle)
        brep_path.parent.mkdir(parents=True, exist_ok=True)
        brep_path.unlink(missing_ok=True)

        with tempfile.TemporaryDirectory(prefix="run-code-") as scratch:
            code_file = Path(scratch) / "code.py"
            code_file.write_text(args.code, encoding="utf-8")
            command = [
                sys.executable,
                "-m",
                "frontiercad.tools.code_runner",
                str(code_file),
                str(brep_path),
            ]
            env = {k: v for k, v in os.environ.items() if k in PASSTHROUGH_ENV}
            env["MPLBACKEND"] = "Agg"
            env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
            stdout_file = Path(scratch) / "stdout.txt"
            stderr_file = Path(scratch) / "stderr.txt"
            with stdout_file.open("wb") as out, stderr_file.open("wb") as err:
                process = subprocess.Popen(  # noqa: S603 - executing agent code is the tool's job
                    command,
                    cwd=self.context.workspace,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    start_new_session=True,
                )
                timed_out, over_memory = self._supervise(process)
            stdout = _read_capped(stdout_file)
            stderr = _read_capped(stderr_file)

        ok = process.returncode == 0 and brep_path.is_file()
        error: str | None = None
        if timed_out:
            error = f"timed out after {self.context.code_timeout_s:g} s"
        elif over_memory:
            megabytes = self.context.code_memory_bytes // 1024**2
            error = f"memory cap of {megabytes} MiB exceeded"
        elif not ok:
            error = f"code exited with status {process.returncode}; see stderr"
        if not ok:
            brep_path.unlink(missing_ok=True)
        return RunCodeOutput(
            ok=ok,
            handle=handle if ok else None,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            memory_exceeded=over_memory,
            error=error,
        )

    def _supervise(self, process: subprocess.Popen[bytes]) -> tuple[bool, bool]:
        """Wait for the child, killing its whole session if it runs too long or its
        resident memory passes the cap. Returns ``(timed_out, over_memory)``."""
        deadline = time.monotonic() + self.context.code_timeout_s
        while True:
            try:
                process.wait(timeout=POLL_INTERVAL_S)
                return False, False
            except subprocess.TimeoutExpired:
                pass
            timed_out = time.monotonic() >= deadline
            over_memory = _session_rss_bytes(process.pid) > self.context.code_memory_bytes
            if timed_out or over_memory:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                return timed_out, over_memory


def _session_rss_bytes(session_id: int) -> int:
    """Total resident memory of every process in the given session."""
    page = os.sysconf("SC_PAGE_SIZE")
    total = 0
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            # Field 6 of /proc/<pid>/stat is the session id; the command name
            # (field 2) may contain spaces, so split after its closing parenthesis.
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            if int(fields[3]) != session_id:
                continue
            total += int((entry / "statm").read_text().split()[1]) * page
        except (OSError, IndexError, ValueError):
            continue
    return total


def _read_capped(path: Path) -> str:
    """Read a captured stream, keeping at most ``MAX_STREAM_CHARS`` characters."""
    size = path.stat().st_size
    with path.open("rb") as handle:
        text = handle.read(MAX_STREAM_CHARS).decode("utf-8", errors="replace")
    if size > MAX_STREAM_CHARS:
        text += f"\n... [{size - MAX_STREAM_CHARS} bytes truncated]"
    return text
