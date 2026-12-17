"""`roamly-mcp`: the Roamly MCP server for local MCP clients such as Claude Desktop.

    ROAMLY_API_URL=http://127.0.0.1:8080 uv run roamly-mcp

It speaks MCP over stdio and forwards each tool call to the running Roamly web API
(`docker compose up`, or `uv run roamly-web` with ROAMLY_API_URL=http://127.0.0.1:8000);
it makes no request at startup, so it starts even when the API is down and tools then
report `api_unreachable`.

stdout carries only MCP messages: diagnostics and logs go to stderr, and while the
server runs the SDK points fd 1 at stderr so stray output cannot reach the wire. The
process needs no LLM key; one found in its environment is removed at startup.

Exit codes: 0 after the client closed stdin; 1 the MCP SDK is not installed (install
the `mcp` extra); 2 invalid configuration.
"""

import argparse
import logging
import os
import sys
from collections.abc import AsyncIterator, MutableMapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

import httpx

from roamly.llm.deepseek import API_KEY_ENV
from roamly.mcp_server.client import RoamlyClient
from roamly.mcp_server.config import (
    API_URL_ENV,
    DEFAULT_API_URL,
    ConfigError,
    MCPConfig,
    load_config,
)

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

SERVER_NAME = "roamly"
EXIT_MISSING_SDK = 1
EXIT_CONFIG = 2
# Secrets the MCP process must never hold: the API process owns them.
SECRET_ENV = (API_KEY_ENV,)

INSTRUCTIONS = (
    "Roamly checks opening hours, closures, and reservation rules in a travel guide "
    "against the official websites of the places it mentions, and reports each claim as "
    "Supported, Contradicted, or Unable to Verify with cited evidence. Runs are made by "
    "the local Roamly app; starting and verifying a run calls a paid LLM, and places "
    "that Roamly cannot match must be confirmed by the user, never guessed."
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AppContext:
    """What every tool call can use (`ctx.request_context.lifespan_context`)."""

    client: RoamlyClient


def build_server(
    config: MCPConfig, *, transport: httpx.AsyncBaseTransport | None = None
) -> "MCPServer[AppContext]":
    """The MCP server with the Roamly tools. Raises ImportError without the `mcp` extra.

    `transport` replaces the network in tests (e.g. `httpx.ASGITransport` or
    `httpx.MockTransport`).
    """
    from mcp.server.mcpserver import MCPServer

    from roamly.mcp_server.tools import register_tools

    @asynccontextmanager
    async def lifespan(server: "MCPServer[AppContext]") -> AsyncIterator[AppContext]:
        async with RoamlyClient(config, transport=transport) as client:
            yield AppContext(client=client)

    server = MCPServer(
        name=SERVER_NAME,
        title="Roamly",
        instructions=INSTRUCTIONS,
        version=_version(),
        log_level="WARNING",
        lifespan=lifespan,
    )
    register_tools(server)
    return server


def drop_secrets(environ: MutableMapping[str, str] = os.environ) -> list[str]:
    """Remove LLM keys from the environment; returns the names that were removed."""
    removed = [name for name in SECRET_ENV if name in environ]
    for name in removed:
        del environ[name]
    return removed


def build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="roamly-mcp",
        description="Serve Roamly to a local MCP client over stdio. "
        f"{API_URL_ENV} sets the Roamly API (default {DEFAULT_API_URL}; "
        "only 127.0.0.1 or localhost).",
    )


def main(argv: Sequence[str] | None = None) -> int:
    build_parser().parse_args(argv)
    # Before the SDK configures logging: plain records, on stderr only.
    logging.basicConfig(
        stream=sys.stderr, level=logging.WARNING, format="roamly-mcp %(levelname)s: %(message)s"
    )
    for name in drop_secrets():
        logger.warning("%s is set but not needed here; it was removed from this process.", name)
    try:
        config = load_config()
    except ConfigError as exc:
        print(f"roamly-mcp: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    try:
        server = build_server(config)
    except ImportError:
        print(
            "roamly-mcp: the MCP SDK is not installed. Install the `mcp` extra, "
            "e.g. `uv sync --extra mcp` in backend/.",
            file=sys.stderr,
        )
        return EXIT_MISSING_SDK
    server.run("stdio")
    return 0


def _version() -> str:
    try:
        return version("roamly")
    except PackageNotFoundError:  # pragma: no cover - running from a source tree
        return "0.0.0"


if __name__ == "__main__":
    sys.exit(main())
