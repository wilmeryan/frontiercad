"""The built-in tools and how an allowlist selects among them."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from frontiercad.tools.analyse import Analyse, CollectAnalysis
from frontiercad.tools.base import Tool, ToolContext, ToolRegistry
from frontiercad.tools.export_step import ExportStep
from frontiercad.tools.files import ListFiles, ReadFile, ViewImage
from frontiercad.tools.interference import CheckInterference
from frontiercad.tools.measure import Measure
from frontiercad.tools.render import Render
from frontiercad.tools.run_code import RunCode
from frontiercad.tools.submit import Submit
from frontiercad.tools.submit_program import SubmitProgram

ALL_TOOL_NAMES: tuple[str, ...] = (
    "run_code",
    "render",
    "measure",
    "check_interference",
    "analyse",
    "analysis_result",
    "export_step",
    "list_files",
    "read_file",
    "view_image",
    "submit",
    "submit_program",
)


def build_registry(context: ToolContext, allowlist: Iterable[str] | None = None) -> ToolRegistry:
    """A registry of the built-in tools, restricted to ``allowlist`` when one is given."""
    available: list[Tool[Any, Any]] = [
        RunCode(context),
        Render(context),
        Measure(context),
        CheckInterference(context),
        Analyse(context),
        CollectAnalysis(context),
        ExportStep(context),
        ListFiles(context),
        ReadFile(context),
        ViewImage(context),
        Submit(context),
        SubmitProgram(context),
    ]
    if allowlist is None:
        return ToolRegistry(available)
    allowed = list(allowlist)
    unknown = set(allowed) - {tool.name for tool in available}
    if unknown:
        raise ValueError(f"unknown tools in allowlist: {sorted(unknown)}")
    return ToolRegistry(tool for tool in available if tool.name in allowed)
