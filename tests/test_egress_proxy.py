from __future__ import annotations

import argparse
import asyncio

import pytest

from frontiercad.sandbox.egress_proxy import EgressProxy, parse_endpoint


def test_parse_endpoint() -> None:
    assert parse_endpoint("API.Anthropic.com:443") == ("api.anthropic.com", 443)
    with pytest.raises(argparse.ArgumentTypeError):
        parse_endpoint("no-port")


def test_is_allowed_matches_host_and_port_exactly() -> None:
    proxy = EgressProxy(frozenset({("api.anthropic.com", 443)}))
    assert proxy.is_allowed("api.anthropic.com", 443)
    assert proxy.is_allowed("API.ANTHROPIC.COM.", 443)
    assert not proxy.is_allowed("api.anthropic.com", 80)
    assert not proxy.is_allowed("evil.api.anthropic.com", 443)
    assert not proxy.is_allowed("example.com", 443)


async def _request(port: int, head: str, payload: bytes = b"") -> tuple[str, bytes]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(head.encode() + b"\r\n\r\n")
    await writer.drain()
    status = (await reader.readuntil(b"\r\n\r\n")).split(b"\r\n")[0].decode()
    echoed = b""
    if payload and " 200 " in status:
        writer.write(payload)
        await writer.drain()
        echoed = await reader.readexactly(len(payload))
    writer.close()
    return status, echoed


def test_tunnels_only_to_allowlisted_destinations() -> None:
    async def scenario() -> None:
        async def echo(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            while data := await reader.read(1024):
                writer.write(data)
                await writer.drain()
            writer.close()

        upstream = await asyncio.start_server(echo, "127.0.0.1", 0)
        upstream_port: int = upstream.sockets[0].getsockname()[1]
        other = await asyncio.start_server(echo, "127.0.0.1", 0)
        other_port: int = other.sockets[0].getsockname()[1]

        proxy = EgressProxy(frozenset({("127.0.0.1", upstream_port)}))
        listener = await asyncio.start_server(proxy.handle_connection, "127.0.0.1", 0)
        port: int = listener.sockets[0].getsockname()[1]
        async with upstream, other, listener:
            allowed = await _request(port, f"CONNECT 127.0.0.1:{upstream_port} HTTP/1.1", b"ping")
            assert allowed == ("HTTP/1.1 200 Connection Established", b"ping")

            denied, _ = await _request(port, f"CONNECT 127.0.0.1:{other_port} HTTP/1.1", b"ping")
            assert denied == "HTTP/1.1 403 Forbidden"

            plain, _ = await _request(port, "GET http://example.com/ HTTP/1.1")
            assert plain == "HTTP/1.1 405 Method Not Allowed"

    asyncio.run(scenario())
