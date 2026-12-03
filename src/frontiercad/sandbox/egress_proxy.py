"""A minimal allowlisting HTTPS CONNECT proxy (standard library only).

Runs as a sidecar next to an agent sandbox that sits on an internal Docker network.
The sandbox has no route to the internet; its only way out is this proxy, which
tunnels CONNECT requests to an explicit list of ``host:port`` destinations and
refuses everything else. It never sees plaintext: TLS is end to end.

    python egress_proxy.py --listen 0.0.0.0:3128 --allow api.anthropic.com:443

This file is run as a script by path, so it must not import frontiercad.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import sys

MAX_HEADER_BYTES = 16 * 1024
CONNECT_TIMEOUT_S = 15.0


class EgressProxy:
    """Tunnels CONNECT requests to allowlisted destinations only."""

    def __init__(self, allowed: frozenset[tuple[str, int]]) -> None:
        self._allowed = allowed

    def is_allowed(self, host: str, port: int) -> bool:
        return (host.lower().rstrip("."), port) in self._allowed

    async def serve(self, host: str, port: int) -> None:
        server = await asyncio.start_server(self.handle_connection, host, port)
        async with server:
            await server.serve_forever()

    async def handle_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            target = await self._read_connect(reader)
            if target is None:
                await self._reply(writer, 405, "Method Not Allowed")
                return
            host, port = target
            if not self.is_allowed(host, port):
                self._log(f"DENY {host}:{port}")
                await self._reply(writer, 403, "Forbidden")
                return
            try:
                upstream_reader, upstream_writer = await asyncio.wait_for(
                    asyncio.open_connection(host, port), CONNECT_TIMEOUT_S
                )
            except (TimeoutError, OSError):
                await self._reply(writer, 502, "Bad Gateway")
                return
            self._log(f"ALLOW {host}:{port}")
            writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            await writer.drain()
            await asyncio.gather(
                self._pipe(reader, upstream_writer), self._pipe(upstream_reader, writer)
            )
        except (OSError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, ValueError):
            pass
        finally:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()

    @staticmethod
    async def _read_connect(reader: asyncio.StreamReader) -> tuple[str, int] | None:
        """Parse the request head; return the CONNECT target or None for anything else."""
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), CONNECT_TIMEOUT_S)
        if len(head) > MAX_HEADER_BYTES:
            raise ValueError("request head too large")
        parts = head.split(b"\r\n", 1)[0].decode("latin-1").split()
        if len(parts) != 3 or parts[0].upper() != "CONNECT":
            return None
        host, _, port = parts[1].rpartition(":")
        return host.strip("[]"), int(port)

    @staticmethod
    async def _reply(writer: asyncio.StreamWriter, status: int, reason: str) -> None:
        writer.write(f"HTTP/1.1 {status} {reason}\r\nConnection: close\r\n\r\n".encode("ascii"))
        await writer.drain()

    @staticmethod
    async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while data := await reader.read(65536):
                writer.write(data)
                await writer.drain()
        except OSError:
            pass
        finally:
            writer.close()

    @staticmethod
    def _log(line: str) -> None:
        sys.stderr.write(line + "\n")
        sys.stderr.flush()


def parse_endpoint(value: str) -> tuple[str, int]:
    """Parse ``host:port``."""
    host, separator, port = value.rpartition(":")
    if not separator or not host:
        raise argparse.ArgumentTypeError(f"expected host:port, got {value!r}")
    return host.lower(), int(port)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Allowlisting HTTPS CONNECT proxy.")
    parser.add_argument("--listen", type=parse_endpoint, default=("0.0.0.0", 3128))  # noqa: S104
    parser.add_argument("--allow", type=parse_endpoint, action="append", default=[])
    args = parser.parse_args(argv)
    asyncio.run(EgressProxy(frozenset(args.allow)).serve(*args.listen))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
