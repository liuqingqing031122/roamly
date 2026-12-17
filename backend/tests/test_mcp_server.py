"""The `roamly-mcp` server: startup, configuration, the shared API client, and stdio.

Offline: the API is replaced by `httpx.MockTransport`, and the stdio tests point the
server at a closed loopback port it never contacts (no tool calls the API yet).
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.mcpserver import Context

from roamly.mcp_server import server as server_module
from roamly.mcp_server.config import MCPConfig
from roamly.mcp_server.server import EXIT_CONFIG, EXIT_MISSING_SDK, build_server, main

CONFIG = MCPConfig(api_url="http://127.0.0.1:8080", timeout_seconds=5)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


# --- In process ------------------------------------------------------------------------


@pytest.mark.anyio
async def test_server_identifies_itself_and_lists_the_roamly_tools() -> None:
    server = build_server(CONFIG, transport=httpx.MockTransport(lambda r: httpx.Response(500)))

    async with Client(server) as client:
        tools = await client.list_tools()
        info, instructions = client.server_info, client.instructions

    assert info is not None and info.name == "roamly"
    assert instructions is not None and "never guessed" in instructions
    assert len(tools.tools) == 6


@pytest.mark.anyio
async def test_tools_share_one_api_client_from_the_lifespan() -> None:
    requests: list[str] = []

    def api(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        return httpx.Response(200, json={"run_id": "r1", "status": "completed"})

    server = build_server(CONFIG, transport=httpx.MockTransport(api))

    @server.tool()
    async def probe(ctx: Context) -> dict[str, Any]:  # a test-only tool
        return await ctx.request_context.lifespan_context.client.get_json("/api/runs/r1")

    async with Client(server) as client:
        result = await client.call_tool("probe", {})

    assert not result.is_error
    assert result.structured_content == {"run_id": "r1", "status": "completed"}
    assert requests == ["http://127.0.0.1:8080/api/runs/r1"]


# --- main() ----------------------------------------------------------------------------


def test_invalid_configuration_exits_before_serving(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ROAMLY_API_URL", "http://example.com:8080")
    served: list[bool] = []
    monkeypatch.setattr(server_module, "build_server", lambda config: served.append(True))

    assert main([]) == EXIT_CONFIG

    out, err = capsys.readouterr()
    assert out == ""  # stdout is reserved for MCP messages
    assert "ROAMLY_API_URL must point to 127.0.0.1 or localhost" in err
    assert served == []


def test_missing_sdk_is_explained(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("ROAMLY_API_URL", raising=False)
    monkeypatch.setitem(sys.modules, "mcp.server.mcpserver", None)  # import fails

    assert main([]) == EXIT_MISSING_SDK

    out, err = capsys.readouterr()
    assert out == "" and "uv sync --extra mcp" in err


def test_llm_keys_are_removed_from_the_process(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ROAMLY_LLM_API_KEY", "test-value-not-a-key")
    monkeypatch.setenv("ROAMLY_API_URL", "ftp://127.0.0.1")  # stop right after startup

    assert main([]) == EXIT_CONFIG

    assert "ROAMLY_LLM_API_KEY" not in os.environ
    out, err = capsys.readouterr()
    assert out == "" and "test-value-not-a-key" not in out + err


def test_entry_point_is_registered() -> None:
    from importlib.metadata import entry_points

    [entry] = [e for e in entry_points(group="console_scripts") if e.name == "roamly-mcp"]
    assert entry.value == "roamly.mcp_server.server:main"


# --- Over real stdio -------------------------------------------------------------------


@pytest.mark.anyio
async def test_mcp_client_connects_over_stdio(tmp_path: Path) -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "roamly.mcp_server.server"],
        env={"ROAMLY_API_URL": "http://127.0.0.1:9"},  # never contacted
        cwd=str(tmp_path),
    )
    with (tmp_path / "stderr.txt").open("w", encoding="utf-8") as errlog:
        async with Client(stdio_client(params, errlog=errlog), read_timeout_seconds=20) as client:
            tools = await client.list_tools()
            info = client.server_info

    assert info is not None and info.name == "roamly"
    assert len(tools.tools) == 6


PING = '{"jsonrpc":"2.0","id":1,"method":"ping"}\n'
SERVE = "import sys; from roamly.mcp_server.server import main; sys.exit(main([]))"


def run_raw(code: str, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    """Send one ping, close stdin, and collect the raw stdout and stderr."""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "ROAMLY_API_URL": "http://127.0.0.1:9",  # never contacted
        "ROAMLY_LLM_API_KEY": "test-value-not-a-key",  # triggers a startup warning
    }
    return subprocess.run(
        [sys.executable, "-c", code],
        input=PING,
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=30,
        check=False,
    )


def non_jsonrpc_lines(stdout: str) -> list[str]:
    bad = []
    for line in stdout.splitlines():
        try:
            ok = json.loads(line).get("jsonrpc") == "2.0"
        except (ValueError, AttributeError):
            ok = False
        if not ok:
            bad.append(line)
    return bad


def test_stdout_carries_only_jsonrpc_and_diagnostics_go_to_stderr(tmp_path: Path) -> None:
    result = run_raw(SERVE, tmp_path)

    assert result.returncode == 0  # the client closed stdin
    assert result.stdout.splitlines() == ['{"jsonrpc":"2.0","id":1,"result":{}}']
    assert non_jsonrpc_lines(result.stdout) == []
    assert "ROAMLY_LLM_API_KEY is set but not needed here" in result.stderr
    assert "test-value-not-a-key" not in result.stdout + result.stderr


def test_the_stdout_check_detects_stray_output(tmp_path: Path) -> None:
    # Control for the test above: output printed outside the SDK's guard is caught.
    result = run_raw("print('stray diagnostic'); " + SERVE, tmp_path)
    assert non_jsonrpc_lines(result.stdout) == ["stray diagnostic"]
