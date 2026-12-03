"""The tool extension point: typed input, typed output, one ``run`` method."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from frontiercad.geometry import SolidModel

HANDLE_PATTERN = re.compile(r"^[a-z0-9-]{1,64}$")
# The file under /workspace/out that is graded.
DELIVERABLE_NAME = "result.step"
# For a task whose answer is a program: the file under /workspace/out that is graded.
PROGRAM_NAME = "program.py"
SUBMITTED_MARKER = "submitted"


class ToolError(Exception):
    """A tool call failed in a way the agent should be told about."""


class ToolInput(BaseModel):
    """Base class for tool inputs. Unknown arguments are rejected."""

    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class PngImage:
    """A PNG image returned by a tool alongside its structured output."""

    label: str
    data: bytes


class ToolOutput(BaseModel):
    """Base class for tool outputs."""

    def images(self) -> tuple[PngImage, ...]:
        """Images to return with the output (none by default)."""
        return ()


class HandleStore:
    """Keeps the solids produced by ``run_code`` on disk so later calls can refer to them."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def path_for(self, handle: str) -> Path:
        if not HANDLE_PATTERN.fullmatch(handle):
            raise ToolError(f"invalid handle: {handle!r}")
        return self._directory / f"{handle}.brep"

    def load(self, handle: str) -> SolidModel:
        from frontiercad.geometry import SolidModel

        path = self.path_for(handle)
        if not path.is_file():
            raise ToolError(
                f"unknown handle: {handle!r}. Handles come from a successful run_code call."
            )
        return SolidModel.from_brep(path)


@dataclass(frozen=True)
class ToolContext:
    """Where the tools operate and the limits they enforce."""

    workspace: Path
    handle_dir: Path
    code_timeout_s: float = 30.0
    code_memory_bytes: int = 2 * 1024**3
    # Shared with the analysis service when the task has one (see tools/analyse.py).
    analysis_dir: Path = Path("/analysis")
    analysis_timeout_s: float = 1200.0

    @property
    def output_dir(self) -> Path:
        return self.workspace / "out"

    @property
    def submitted(self) -> bool:
        """Whether the final answer has been handed in with the submit tool."""
        return (self.handle_dir / SUBMITTED_MARKER).exists()

    def mark_submitted(self) -> None:
        self.handle_dir.mkdir(parents=True, exist_ok=True)
        (self.handle_dir / SUBMITTED_MARKER).touch()

    @property
    def handles(self) -> HandleStore:
        return HandleStore(self.handle_dir)

    def resolve_in_workspace(self, relative: str) -> Path:
        """Resolve a workspace-relative path, refusing anything that escapes the workspace."""
        root = self.workspace.resolve()
        path = (root / relative).resolve()
        if path != root and root not in path.parents:
            raise ToolError(f"path is outside the workspace: {relative!r}")
        return path


InT = TypeVar("InT", bound=ToolInput)
OutT = TypeVar("OutT", bound=ToolOutput)


class Tool(ABC, Generic[InT, OutT]):
    """One tool the agent can call."""

    def __init__(self, context: ToolContext) -> None:
        self._context = context

    @property
    def context(self) -> ToolContext:
        return self._context

    @property
    @abstractmethod
    def name(self) -> str:
        """The tool name the agent uses."""

    @property
    @abstractmethod
    def description(self) -> str:
        """What the tool does, shown to the agent."""

    @property
    @abstractmethod
    def input_model(self) -> type[InT]:
        """The pydantic model of the tool's arguments."""

    @abstractmethod
    def run(self, args: InT) -> OutT:
        """Execute the tool. Raise :class:`ToolError` for failures the agent caused."""

    def invoke(self, arguments: Mapping[str, object]) -> OutT:
        """Validate raw arguments and run the tool. Refused once an answer is submitted."""
        if self.context.submitted:
            raise ToolError("the task has ended: the final answer has been submitted")
        return self.run(self.input_model.model_validate(arguments))

    def input_schema(self) -> dict[str, Any]:
        """JSON schema of the arguments."""
        return self.input_model.model_json_schema()


class ToolRegistry:
    """The tools a server exposes, in registration order."""

    def __init__(self, tools: Iterable[Tool[Any, Any]] = ()) -> None:
        self._tools: dict[str, Tool[Any, Any]] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool[Any, Any]) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} is already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool[Any, Any]:
        try:
            return self._tools[name]
        except KeyError:
            raise KeyError(f"unknown tool: {name!r}") from None

    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    def tools(self) -> tuple[Tool[Any, Any], ...]:
        return tuple(self._tools.values())
