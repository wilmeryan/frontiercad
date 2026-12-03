"""The MCP tool server that runs inside the sandbox: ``python -m frontiercad.tools.server``."""

from __future__ import annotations

import argparse
import asyncio
import base64
import os
from pathlib import Path
from typing import Any

from fastmcp import FastMCP
from fastmcp.tools import Tool as McpTool
from fastmcp.tools import ToolResult
from mcp.types import ContentBlock, ImageContent, TextContent
from pydantic import ValidationError

from frontiercad.tools.base import Tool, ToolContext, ToolError, ToolRegistry
from frontiercad.tools.registry import build_registry

SERVER_NAME = "frontiercad"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MCP_PATH = "/mcp"
ALLOWLIST_ENV = "FRONTIERCAD_TOOLS"


class McpToolBinding(McpTool):
    """Exposes one frontiercad :class:`Tool` through FastMCP."""

    def __init__(self, tool: Tool[Any, Any]) -> None:
        super().__init__(
            name=tool.name, description=tool.description, parameters=tool.input_schema()
        )
        self._tool = tool

    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        try:
            output = await asyncio.to_thread(self._tool.invoke, arguments)
        except ValidationError as exc:
            return self._error(f"invalid arguments for {self._tool.name}: {exc}")
        except ToolError as exc:
            return self._error(str(exc))
        content: list[ContentBlock] = [TextContent(type="text", text=output.model_dump_json())]
        for image in output.images():
            content.append(
                ImageContent(
                    type="image",
                    data=base64.b64encode(image.data).decode("ascii"),
                    mime_type="image/png",
                )
            )
        return ToolResult(content=content)

    @staticmethod
    def _error(message: str) -> ToolResult:
        return ToolResult(content=[TextContent(type="text", text=message)], is_error=True)


def build_server(registry: ToolRegistry) -> FastMCP:
    """A FastMCP server exposing every tool in ``registry``."""
    server: FastMCP = FastMCP(SERVER_NAME)
    for tool in registry.tools():
        server.add_tool(McpToolBinding(tool))
    return server


def allowlist_from_env() -> list[str] | None:
    raw = os.environ.get(ALLOWLIST_ENV)
    if raw is None:
        return None
    return [name for name in (part.strip() for part in raw.split(",")) if name]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m frontiercad.tools.server")
    parser.add_argument("--workspace", type=Path, default=Path("/workspace"))
    parser.add_argument("--handle-dir", type=Path, default=Path("/var/lib/frontiercad/handles"))
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--transport",
        choices=("http", "stdio"),
        default="http",
        help="stdio lets an MCP client launch the server itself (used by Harbor tasks)",
    )
    args = parser.parse_args(argv)

    context = ToolContext(workspace=args.workspace, handle_dir=args.handle_dir)
    server = build_server(build_registry(context, allowlist_from_env()))
    if args.transport == "stdio":
        server.run(transport="stdio", show_banner=False)
    else:
        server.run(
            transport="http", host=args.host, port=args.port, path=MCP_PATH, show_banner=False
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
