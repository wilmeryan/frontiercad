"""The sandbox tool set and its MCP server.

Tool classes are importable without the geometry kernel; anything that touches
CadQuery is imported inside ``run``.
"""

from frontiercad.tools.base import (
    PngImage,
    Tool,
    ToolContext,
    ToolError,
    ToolInput,
    ToolOutput,
    ToolRegistry,
)
from frontiercad.tools.registry import ALL_TOOL_NAMES, build_registry

__all__ = [
    "ALL_TOOL_NAMES",
    "PngImage",
    "Tool",
    "ToolContext",
    "ToolError",
    "ToolInput",
    "ToolOutput",
    "ToolRegistry",
    "build_registry",
]
