"""The MCP server's HTTP client for the Roamly API (offline: mock and in-process API)."""

import json
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from test_web_api import Backend

from roamly.main import create_app
from roamly.mcp_server.client import RoamlyAPIError, RoamlyClient
from roamly.mcp_server.config import MCPConfig

pytestmark = pytest.mark.anyio

CONFIG = MCPConfig(api_url="http://127.0.0.1:8080", timeout_seconds=5)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def mock(handler: Callable[[httpx.Request], httpx.Response]) -> RoamlyClient:
    return RoamlyClient(CONFIG, transport=httpx.MockTransport(handler))


def raising(exc: Exception) -> RoamlyClient:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc

    return mock(handler)


async def error_of(client: RoamlyClient, path: str = "/api/runs/x") -> RoamlyAPIError:
    async with client:
        with pytest.raises(RoamlyAPIError) as info:
            await client.get_json(path)
    return info.value


# --- Requests --------------------------------------------------------------------------


async def test_requests_go_to_the_configured_origin_without_credentials() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(202, json={"run_id": "r", "status": "preparing"})

    async with mock(handler) as client:
        body = await client.post_json("/api/runs", {"guide_text": "g", "destination": "d"})

    assert body == {"run_id": "r", "status": "preparing"}
    [request] = seen
    assert str(request.url) == "http://127.0.0.1:8080/api/runs"
    assert request.headers["host"] == "127.0.0.1:8080"
    assert json.loads(request.content) == {"guide_text": "g", "destination": "d"}
    assert "authorization" not in request.headers and "cookie" not in request.headers
    assert request.headers["user-agent"].startswith("roamly-mcp/")


async def test_text_responses_are_returned_as_text() -> None:
    async with mock(lambda r: httpx.Response(200, text="# Report\n")) as client:
        assert await client.get_text("/api/runs/x/report.md") == "# Report\n"


@pytest.mark.parametrize(
    "path",
    [
        "/health",
        "api/runs",
        "/api",
        "/api/",
        "/api//runs",
        "/api/runs/../../etc",
        "/api/runs?x=1",
        "/api/runs#x",
        "//example.com/api/runs",
        "http://example.com/api/runs",
        "/api/runs/a b",
        "/api/runs/%2e%2e",
    ],
)
async def test_paths_outside_the_api_are_refused_before_any_request(path: str) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={})

    async with mock(handler) as client:
        with pytest.raises(ValueError, match="not a Roamly API path"):
            await client.get_json(path)
    assert calls == []


async def test_environment_proxies_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.example:3128")
    monkeypatch.setenv("ALL_PROXY", "http://proxy.example:3128")
    client = RoamlyClient(CONFIG)
    try:
        assert client._client.trust_env is False
        assert client._client._mounts == {}  # no proxy transport was configured
    finally:
        await client.aclose()


# --- Errors ----------------------------------------------------------------------------


async def test_api_errors_keep_code_message_and_status() -> None:
    body = {"error": {"code": "run_not_found", "message": "No such run."}}
    error = await error_of(mock(lambda r: httpx.Response(404, json=body)))
    assert error.as_dict() == {
        "code": "run_not_found",
        "message": "No such run.",
        "status_code": 404,
    }


async def test_api_error_text_is_cleaned_and_shortened() -> None:
    body = {"error": {"code": "x\nbad", "message": "line\r\nbreak\x00" + "a" * 2000}}
    error = await error_of(mock(lambda r: httpx.Response(422, json=body)))
    assert error.code == "x bad"
    assert error.message.startswith("line break") and len(error.message) == 500


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(502, text="<html>Bad Gateway</html>"),
        httpx.Response(500, json={"detail": "Internal Server Error"}),
        httpx.Response(400, json={"error": "oops"}),
        httpx.Response(400, json={"error": {"code": 1, "message": None}}),
        httpx.Response(503, json=["not", "an", "object"]),
    ],
)
async def test_other_errors_show_only_the_status(response: httpx.Response) -> None:
    error = await error_of(mock(lambda r: response))
    assert error.code == "api_error"
    assert error.message == f"The Roamly API answered with HTTP {response.status_code}."
    assert "Bad Gateway" not in error.message


@pytest.mark.parametrize(
    "response",
    [httpx.Response(200, text="not json"), httpx.Response(200, json=[1, 2])],
)
async def test_unexpected_success_bodies_are_invalid_responses(response: httpx.Response) -> None:
    error = await error_of(mock(lambda r: response))
    assert (error.code, error.status_code) == ("invalid_response", 200)


async def test_redirects_are_not_followed() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(302, headers={"Location": "http://evil.example/steal"})

    error = await error_of(mock(handler))
    assert (error.code, error.status_code) == ("unexpected_redirect", 302)
    assert calls == ["http://127.0.0.1:8080/api/runs/x"]


async def test_connection_failure_explains_how_to_start_the_api() -> None:
    error = await error_of(raising(httpx.ConnectError("refused")))
    assert error.code == "api_unreachable" and error.status_code is None
    assert "http://127.0.0.1:8080" in error.message and "docker compose up" in error.message


@pytest.mark.parametrize(
    "exc", [httpx.ReadTimeout("slow"), httpx.ConnectTimeout("slow"), httpx.PoolTimeout("x")]
)
async def test_timeouts(exc: Exception) -> None:
    error = await error_of(raising(exc))
    assert error.code == "api_timeout" and "did not answer in time" in error.message


async def test_other_transport_errors_are_unreachable() -> None:
    error = await error_of(raising(httpx.RemoteProtocolError("reset")))
    assert error.code == "api_unreachable"


async def test_a_closed_port_is_unreachable() -> None:
    # Port 9 (discard) on loopback: refused at once on a normal machine, no network used.
    client = RoamlyClient(MCPConfig(api_url="http://127.0.0.1:9", timeout_seconds=2))
    error = await error_of(client)
    assert error.code in ("api_unreachable", "api_timeout")


# --- Against the real API, in process ----------------------------------------------


def api_client(tmp_path: Path, api_url: str = "http://127.0.0.1:8080") -> RoamlyClient:
    backend = Backend(tmp_path / "web")
    app = create_app(backend.runs, allowed_hosts=["127.0.0.1"])
    return RoamlyClient(
        MCPConfig(api_url=api_url, timeout_seconds=5), transport=httpx.ASGITransport(app=app)
    )


async def test_real_api_errors_are_mapped(tmp_path: Path) -> None:
    async with api_client(tmp_path) as client:
        with pytest.raises(RoamlyAPIError) as unknown:
            await client.get_json("/api/runs/20260101-000000-abcdef")
        with pytest.raises(RoamlyAPIError) as invalid:
            await client.post_json("/api/runs", {"guide_text": "", "destination": "Porto"})

    assert (unknown.value.status_code, unknown.value.code) == (404, "run_not_found")
    assert (invalid.value.status_code, invalid.value.code) == (422, "invalid_request")
    assert "guide_text" in invalid.value.message


async def test_real_api_host_check_is_reported(tmp_path: Path) -> None:
    # This API accepts only Host 127.0.0.1, so "localhost" is refused by LocalHostOnly.
    async with api_client(tmp_path, "http://localhost:8080") as client:
        with pytest.raises(RoamlyAPIError) as info:
            await client.get_json("/api/runs/20260101-000000-abcdef")
    assert (info.value.status_code, info.value.code) == (400, "invalid_host")
