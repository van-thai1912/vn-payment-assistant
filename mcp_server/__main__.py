"""uv run python -m mcp_server: the MCP server over stdio (mcp_server.server).

The protocol gets its own copies of stdin and stdout (protocol_streams). Then fd 0 points at the
null device and fd 1 at stderr, as do Windows' standard handles and sys.stdin and sys.stdout:
- a stray print, from Python or from a native library writing to fd 1, goes to the log instead
  of breaking a protocol message;
- on Windows a native runtime that queries the standard input while it loads (scipy.special's,
  imported with bge-m3) would otherwise wait behind the transport's blocking read of the stdin
  pipe, which never returns while the client waits: the background load of the index froze.
Logs go to stderr, and Hugging Face telemetry is off.
"""

from __future__ import annotations

import logging
import os
import sys
from io import TextIOWrapper
from typing import TextIO

STD_INPUT_HANDLE, STD_OUTPUT_HANDLE = -10, -11


def protocol_streams() -> tuple[TextIO, TextIO]:
    """The protocol's own stdin and stdout; everything else reads the null device and writes to
    stderr from here on (see the module docstring)."""
    sys.stdout.flush()
    proto_in = TextIOWrapper(os.fdopen(os.dup(0), "rb"), encoding="utf-8", errors="replace")
    proto_out = TextIOWrapper(os.fdopen(os.dup(1), "wb"), encoding="utf-8")
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    os.dup2(2, 1)
    if sys.platform == "win32":
        import ctypes
        import msvcrt

        kernel32 = ctypes.windll.kernel32
        kernel32.SetStdHandle(STD_INPUT_HANDLE, msvcrt.get_osfhandle(0))
        kernel32.SetStdHandle(STD_OUTPUT_HANDLE, msvcrt.get_osfhandle(1))
    sys.stdin = open(os.devnull, encoding="utf-8")  # noqa: SIM115 (for the process's life)
    sys.stdout = sys.stderr
    return proto_in, proto_out


async def serve(proto_in: TextIO, proto_out: TextIO) -> None:
    import anyio
    from mcp.server.stdio import stdio_server

    from mcp_server.server import Runtime, build_server

    runtime = Runtime.start()  # the index and bge-m3 load in the background
    server = build_server(runtime)
    async with stdio_server(stdin=anyio.wrap_file(proto_in), stdout=anyio.wrap_file(proto_out)) as (
        read_stream,
        write_stream,
    ):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def main() -> int:
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    logging.basicConfig(
        stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(name)s: %(message)s"
    )
    proto_in, proto_out = protocol_streams()
    import anyio

    anyio.run(serve, proto_in, proto_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
