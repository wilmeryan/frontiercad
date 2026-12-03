"""Command-line MCP client for the tool server: ``python -m frontiercad.tools.client``.

Harnesses that drive the model from outside the sandbox use this to reach the tool
server over its loopback HTTP endpoint. Every command prints one JSON document.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from fastmcp import Client
from mcp.types import ImageContent, TextContent
from pydantic import BaseModel, JsonValue

from frontiercad.tools.server import DEFAULT_HOST, DEFAULT_PORT, MCP_PATH


class ToolRequest(BaseModel):
    """A tool call as written to a request file."""

    name: str
    arguments: dict[str, JsonValue]


class ToolClient:
    """Thin synchronous facade over the FastMCP client."""

    def __init__(self, url: str) -> None:
        self._url = url

    def ping(self) -> dict[str, JsonValue]:
        return asyncio.run(self._ping())

    def list_tools(self) -> dict[str, JsonValue]:
        return asyncio.run(self._list_tools())

    def call(self, request: ToolRequest) -> dict[str, JsonValue]:
        return asyncio.run(self._call(request))

    async def _ping(self) -> dict[str, JsonValue]:
        # Listing tools exercises the whole request path, which a bare ping does not.
        async with Client(self._url) as client:
            return {"ok": True, "tools": len(await client.list_tools())}

    async def _list_tools(self) -> dict[str, JsonValue]:
        async with Client(self._url) as client:
            tools = await client.list_tools()
        return {
            "tools": [
                {
                    "name": tool.name,
                    "description": tool.description or "",
                    "input_schema": tool.input_schema,
                }
                for tool in tools
            ]
        }

    async def _call(self, request: ToolRequest) -> dict[str, JsonValue]:
        async with Client(self._url) as client:
            result = await client.call_tool_mcp(request.name, dict(request.arguments))
        content: list[JsonValue] = []
        for block in result.content:
            if isinstance(block, TextContent):
                content.append({"type": "text", "text": block.text})
            elif isinstance(block, ImageContent):
                content.append({"type": "image", "mime_type": block.mime_type, "data": block.data})
        return {"is_error": bool(result.is_error), "content": content}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m frontiercad.tools.client")
    parser.add_argument("--url", default=f"http://{DEFAULT_HOST}:{DEFAULT_PORT}{MCP_PATH}")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ping")
    commands.add_parser("list")
    call = commands.add_parser("call")
    call.add_argument("--request-file", type=Path, required=True)
    args = parser.parse_args(argv)

    client = ToolClient(args.url)
    if args.command == "ping":
        document = client.ping()
    elif args.command == "list":
        document = client.list_tools()
    else:
        document = client.call(ToolRequest.model_validate_json(args.request_file.read_bytes()))
    sys.stdout.write(json.dumps(document) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
