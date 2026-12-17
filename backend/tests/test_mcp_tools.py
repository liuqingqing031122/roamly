"""The six Roamly MCP tools, called over the MCP protocol against the real web API.

Offline: the API is the FastAPI app with the fake LLM, places, and websites of
`test_web_api.Backend` (phases run inline), reached through `httpx.ASGITransport`.
"""

from pathlib import Path
from typing import Any

import httpx
import pytest
from mcp import Client
from mcp_types import CallToolResult
from test_run_pipeline import ScriptedLLM, Sites
from test_web_api import CHOOSE_ALL, DESTINATION, GUIDE_TEXT, LELLO, SEARCH_RESULTS, Backend

from roamly.llm import LLMAPIError
from roamly.main import create_app
from roamly.mcp_server.config import MCPConfig
from roamly.mcp_server.server import build_server

pytestmark = pytest.mark.anyio

CONFIG = MCPConfig(api_url="http://127.0.0.1:8080", timeout_seconds=5)
TOOLS = {
    "start_verification",
    "get_verification_status",
    "search_place",
    "confirm_places",
    "continue_verification",
    "get_verification_result",
}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The pipeline caches use relative paths; keep them inside the test directory."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / ".roamly_runs" / "web"


class Recording(httpx.AsyncBaseTransport):
    """Passes requests to another transport and records "METHOD /path"."""

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self.inner = inner
        self.requests: list[str] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(f"{request.method} {request.url.path}")
        return await self.inner.handle_async_request(request)


def api_transport(backend: Backend) -> Recording:
    app = create_app(backend.runs, allowed_hosts=["127.0.0.1"])
    return Recording(httpx.ASGITransport(app=app))


async def call(transport: httpx.AsyncBaseTransport, tool: str, **args: Any) -> CallToolResult:
    async with Client(build_server(CONFIG, transport=transport)) as client:
        return await client.call_tool(tool, args)


def ok(result: CallToolResult) -> dict[str, Any]:
    assert not result.is_error, result.content
    assert result.structured_content is not None
    return result.structured_content


def error_text(result: CallToolResult) -> str:
    """The tool's own error text, without the SDK's "Error executing tool <name>: " prefix."""
    assert result.is_error
    text = "".join(getattr(block, "text", "") for block in result.content)
    assert text.startswith("Error executing tool "), text
    return text.split(": ", 1)[1]


def outcomes(view: dict[str, Any]) -> list[tuple[str, str, str | None, str | None]]:
    return [(p["place_name"], p["outcome"], p["provider_id"], p["website"]) for p in view["places"]]


async def start(transport: httpx.AsyncBaseTransport) -> dict[str, Any]:
    return ok(
        await call(transport, "start_verification", guide_text=GUIDE_TEXT, destination=DESTINATION)
    )


# --- Discovery -------------------------------------------------------------------------


async def test_tools_are_listed_with_schemas_and_annotations() -> None:
    async with Client(build_server(CONFIG)) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}

    assert set(tools) == TOOLS
    for tool in tools.values():
        assert tool.description and tool.annotations is not None and tool.output_schema
        assert "ctx" not in tool.input_schema["properties"]

    def hints(name: str) -> tuple[bool | None, bool | None]:
        annotations = tools[name].annotations
        assert annotations is not None
        return annotations.read_only_hint, annotations.open_world_hint

    assert hints("get_verification_status") == (True, False)
    assert hints("get_verification_result") == (True, False)
    assert hints("start_verification") == (False, True)
    assert hints("continue_verification") == (False, True)
    assert hints("search_place") == (False, True)
    assert hints("confirm_places") == (False, False)

    for paid in ("start_verification", "continue_verification"):
        assert "paid LLM" in (tools[paid].description or "")
    assert "never choose" in (tools["confirm_places"].description or "")

    run_id = tools["get_verification_status"].input_schema["properties"]["run_id"]
    assert run_id["pattern"] == r"^\d{8}-\d{6}-[0-9a-f]{6}$"
    result_args = tools["get_verification_result"].input_schema
    assert result_args["required"] == ["run_id"]
    assert result_args["properties"]["format"]["enum"] == ["summary", "report"]
    assert set(tools["confirm_places"].input_schema["required"]) == {"run_id", "decisions"}


# --- Workflows -------------------------------------------------------------------------


async def test_places_resolved_automatically_go_straight_to_verification(root: Path) -> None:
    backend = Backend(root)
    backend.fake_search.results.update(
        {
            "Lello Bookshop": [LELLO.model_copy(update={"name": "Lello Bookshop"})],
            "Majestic Café": SEARCH_RESULTS["Majestic Café"][:1],
        }
    )
    api = api_transport(backend)

    started = await start(api)
    assert started["status"] == "ready_to_verify"
    assert started["places_to_confirm"] is None
    assert "Ask the user before calling continue_verification" in started["next_step"]
    # Every automatic match is shown with the place and website that will be checked.
    assert outcomes(started) == [
        ("Lello Bookshop", "matched_automatically", "node/1", "https://lello.example/"),
        ("Torre dos Clérigos", "matched_automatically", "node/2", "https://torre.example/"),
        ("Majestic Café", "matched_automatically", "node/3", "https://cafe.example/"),
    ]
    assert started["places"][1]["display_name"] == "Torre dos Clérigos, Porto, Portugal"

    run_id = started["run_id"]
    done = ok(await call(api, "continue_verification", run_id=run_id))
    assert done["status"] == "completed" and done["summary"]["total"] == 5
    assert outcomes(done) == outcomes(started)
    assert api.requests[-4:] == [
        f"GET /api/runs/{run_id}",
        f"POST /api/runs/{run_id}/verify",
        f"GET /api/runs/{run_id}",
        f"GET /api/runs/{run_id}/places",
    ]
    result = ok(await call(api, "get_verification_result", run_id=run_id))
    assert outcomes(result) == outcomes(started)


async def test_ambiguous_places_are_listed_for_the_user(root: Path) -> None:
    api = api_transport(Backend(root))

    started = await start(api)

    run_id = started["run_id"]
    assert started["status"] == "needs_confirmation"
    assert started["step"] == "2/7 Resolving places"
    assert started["web_url"] == f"http://127.0.0.1:8080/runs/{run_id}"
    assert outcomes(started) == [
        ("Lello Bookshop", "needs_confirmation", None, None),
        ("Torre dos Clérigos", "matched_automatically", "node/2", "https://torre.example/"),
        ("Majestic Café", "needs_confirmation", None, None),
    ]
    lello, majestic = started["places_to_confirm"]
    assert (lello["index"], lello["place_name"], lello["hint"]) == (
        0,
        "Lello Bookshop",
        "no_candidates",
    )
    assert lello["candidates"] == []
    assert majestic["index"] == 2 and majestic["claim_ids"]
    assert majestic["candidates"][0] == {
        "provider_id": "node/3",
        "search_name": None,
        "name": "Majestic Café",
        "display_name": "Majestic Café, Porto, Portugal",
        "category": None,
        "area": "inside",
        "website": "https://cafe.example/",
    }
    assert "Never choose for the user" in started["next_step"]
    # The status tool shows the same, and it only reads.
    status = ok(await call(api, "get_verification_status", run_id=run_id))
    assert status["places_to_confirm"] == started["places_to_confirm"]
    assert api.requests[-2:] == [f"GET /api/runs/{run_id}", f"GET /api/runs/{run_id}/places"]


async def test_search_confirm_verify_and_results(root: Path) -> None:
    backend = Backend(root)
    api = api_transport(backend)
    run_id = (await start(api))["run_id"]

    found = ok(await call(api, "search_place", run_id=run_id, index=0, name="Livraria Lello"))
    assert [c["provider_id"] for c in found["candidates"]] == ["node/1"]
    assert found["candidates"][0]["search_name"] == "Livraria Lello"
    assert (found["repeated"], found["searches_used"]) == (False, 1)
    status = ok(await call(api, "get_verification_status", run_id=run_id))
    assert status["places_to_confirm"][0]["candidates"] == found["candidates"]

    confirmed = ok(await call(api, "confirm_places", run_id=run_id, decisions=CHOOSE_ALL))
    assert confirmed["status"] == "ready_to_verify"
    assert confirmed["places_to_confirm"] is None
    assert outcomes(confirmed) == [
        ("Lello Bookshop", "chosen_by_user", "node/1", "https://lello.example/"),
        ("Torre dos Clérigos", "matched_automatically", "node/2", "https://torre.example/"),
        ("Majestic Café", "chosen_by_user", "node/3", "https://cafe.example/"),
    ]

    done = ok(await call(api, "continue_verification", run_id=run_id))
    assert done["status"] == "completed"
    assert "get_verification_result" in done["next_step"]

    summary = ok(await call(api, "get_verification_result", run_id=run_id))
    full = backend.client.get(f"/api/runs/{run_id}/results").json()
    assert summary["format"] == "summary" and summary["summary"] == full["summary"]
    assert "guide_text" not in summary and "segments" not in summary
    assert [c["claim_id"] for c in summary["claims"]] == [c["claim_id"] for c in full["claims"]]
    for mine, theirs in zip(summary["claims"], full["claims"], strict=True):
        # Verdicts, explanations, reasons, citations, and every quote are kept verbatim.
        assert (mine["outcome"], mine["verdict"]) == (theirs["label"], theirs["verdict"])
        assert (mine["explanation"], mine["reason"]) == (
            theirs["explanation"],
            theirs["reason_text"],
        )
        assert mine["guide_excerpt"] == theirs["original_excerpt"]
        assert mine["checked_url"] == theirs["checked_url"]
        assert mine["evidence"] == [
            {"quote": e["excerpt"], "source_url": e["source_url"], "cited": e["cited"]}
            for e in theirs["evidence"]
        ]
        assert "anchor" not in mine
    assert any(e["cited"] and e["source_url"] for c in summary["claims"] for e in c["evidence"])
    assert any("does not mean the claim is false" in note for note in summary["notes"])
    assert len(str(summary)) < len(str(full))

    report = ok(await call(api, "get_verification_result", run_id=run_id, format="report"))
    expected = backend.client.get(f"/api/runs/{run_id}/report.md").text
    assert report["report_markdown"] == expected and report["claims"] is None
    assert report["summary"] == full["summary"]
    assert summary["places"] == report["places"] == confirmed["places"]


async def test_skipped_places_are_recorded(root: Path) -> None:
    api = api_transport(Backend(root))
    run_id = (await start(api))["run_id"]
    decisions = [{"index": 0, "action": "skip"}, {"index": 2, "action": "skip"}]

    confirmed = ok(await call(api, "confirm_places", run_id=run_id, decisions=decisions))

    assert outcomes(confirmed) == [
        ("Lello Bookshop", "skipped", None, None),
        ("Torre dos Clérigos", "matched_automatically", "node/2", "https://torre.example/"),
        ("Majestic Café", "skipped", None, None),
    ]


# --- Invalid decisions -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("decisions", "code"),
    [
        ([{"index": 0, "action": "skip"}], "incomplete_confirmation"),
        (
            [
                {"index": 0, "action": "skip"},
                {"index": 2, "action": "choose", "provider_id": "node/999"},
            ],
            "unknown_candidate",
        ),
        (
            [
                {"index": 0, "action": "choose", "provider_id": "node/1", "search_name": "Lello"},
                {"index": 2, "action": "skip"},
            ],
            "unknown_search",
        ),
        (
            [{"index": 0, "action": "skip"}, {"index": 0, "action": "skip"}],
            "duplicate_decision",
        ),
        (
            [
                {"index": 0, "action": "skip"},
                {"index": 1, "action": "skip"},
                {"index": 2, "action": "skip"},
            ],
            "place_already_resolved",
        ),
        ([{"index": 0, "action": "choose"}, {"index": 2, "action": "skip"}], "invalid_request"),
    ],
)
async def test_invalid_decisions_are_errors_with_guidance(
    decisions: list[dict[str, Any]], code: str, root: Path
) -> None:
    api = api_transport(Backend(root))
    run_id = (await start(api))["run_id"]

    text = error_text(await call(api, "confirm_places", run_id=run_id, decisions=decisions))

    assert text.startswith(f"{code}: ")
    if code != "invalid_request":
        assert "exactly as listed" in text
    status = ok(await call(api, "get_verification_status", run_id=run_id))
    assert status["status"] == "needs_confirmation"  # nothing was recorded


@pytest.mark.parametrize(
    "decisions",
    [
        [],
        [{"index": -1, "action": "skip"}],
        [{"index": 0, "action": "pick"}],
        [{"index": 0, "action": "skip", "website": "http://evil.example"}],
    ],
)
async def test_malformed_decisions_never_reach_the_api(
    decisions: list[dict[str, Any]], root: Path
) -> None:
    api = api_transport(Backend(root))
    run_id = (await start(api))["run_id"]
    before = len(api.requests)

    assert (await call(api, "confirm_places", run_id=run_id, decisions=decisions)).is_error
    assert len(api.requests) == before


async def test_search_errors(root: Path) -> None:
    api = api_transport(Backend(root, search_limit=1))
    run_id = (await start(api))["run_id"]

    resolved = await call(api, "search_place", run_id=run_id, index=1, name="Torre")
    assert error_text(resolved).startswith("place_already_resolved: ")
    ok(await call(api, "search_place", run_id=run_id, index=0, name="Livraria Lello"))
    limited = await call(api, "search_place", run_id=run_id, index=2, name="Majestic")
    assert error_text(limited).startswith("search_limit: ")
    assert "skip the place" in error_text(limited)


# --- Run ids ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tool", ["get_verification_status", "continue_verification", "get_verification_result"]
)
async def test_unknown_run_id(tool: str, root: Path) -> None:
    api = api_transport(Backend(root))

    text = error_text(await call(api, tool, run_id="20260101-000000-abcdef"))

    assert text.startswith("run_not_found: No such run.")
    assert "start_verification" in text


@pytest.mark.parametrize(
    "run_id",
    ["", "../../etc/passwd", "20260101-000000-ABCDEF", "x" * 30, "20260101-000000-abcdef/"],
)
async def test_malformed_run_ids_make_no_request(run_id: str, root: Path) -> None:
    api = api_transport(Backend(root))

    for tool, extra in [
        ("get_verification_status", {}),
        ("search_place", {"index": 0, "name": "Lello"}),
        ("confirm_places", {"decisions": [{"index": 0, "action": "skip"}]}),
        ("continue_verification", {}),
        ("get_verification_result", {}),
    ]:
        assert (await call(api, tool, run_id=run_id, **extra)).is_error, tool
    assert api.requests == []


# --- Configuration and connection ------------------------------------------------------


async def test_missing_backend_configuration(root: Path) -> None:
    backend = Backend(
        root, preflight=lambda: "The server is not configured: ROAMLY_LLM_API_KEY is not set."
    )
    api = api_transport(backend)

    result = await call(api, "start_verification", guide_text=GUIDE_TEXT, destination=DESTINATION)

    text = error_text(result)
    assert text.startswith("not_configured: The server is not configured")
    assert "Nothing was run" in text
    assert backend.llm.calls == []


def failing(exc: Exception) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc

    return httpx.MockTransport(handler)


@pytest.mark.parametrize(
    ("exc", "code"),
    [
        (httpx.ConnectError("refused"), "api_unreachable"),
        (httpx.ReadTimeout("slow"), "api_timeout"),
    ],
)
async def test_api_down_or_slow(exc: Exception, code: str) -> None:
    for tool, args in [
        ("start_verification", {"guide_text": "g", "destination": "Porto"}),
        ("get_verification_status", {"run_id": "20260101-000000-abcdef"}),
    ]:
        text = error_text(await call(failing(exc), tool, **args))
        assert text.startswith(f"{code}: ") and "127.0.0.1:8080" in text


async def test_unexpected_api_answers_are_invalid_responses() -> None:
    api = httpx.MockTransport(lambda r: httpx.Response(200, json={"status": "odd"}))

    text = error_text(await call(api, "get_verification_status", run_id="20260101-000000-abcdef"))

    assert text.startswith("invalid_response: ")


async def test_input_limits_are_checked_before_the_api(root: Path) -> None:
    api = api_transport(Backend(root))

    too_long = await call(api, "start_verification", guide_text="x" * 30_001, destination="Porto")
    empty = await call(api, "start_verification", guide_text="", destination="Porto")

    assert too_long.is_error and empty.is_error and api.requests == []


async def test_api_validation_is_reported(root: Path) -> None:
    api = api_transport(Backend(root))

    text = error_text(
        await call(api, "start_verification", guide_text="g", destination="Porto\nPortugal")
    )

    assert text.startswith("invalid_request: destination: The destination must be a single line")


# --- Recovery and state checks ---------------------------------------------------------


async def test_failed_run_is_retried(root: Path) -> None:
    llm = ScriptedLLM(fail={"extraction": LLMAPIError("unavailable", status_code=503)})
    backend = Backend(root, llm=llm)
    api = api_transport(backend)

    started = await start(api)
    assert started["status"] == "failed" and started["error"].startswith("Step 1/7")
    assert "continue_verification" in started["next_step"]

    llm.fail.clear()
    resumed = ok(await call(api, "continue_verification", run_id=started["run_id"]))
    assert resumed["status"] == "needs_confirmation" and resumed["error"] is None
    assert f"POST /api/runs/{started['run_id']}/retry" in api.requests


async def test_interrupted_run_is_resumed(root: Path) -> None:
    before = Backend(root, start_task=lambda task: None)  # the phase never runs
    run_id = before.create()

    restarted = api_transport(Backend(root))  # a new API process
    status = ok(await call(restarted, "get_verification_status", run_id=run_id))
    assert status["status"] == "interrupted"

    resumed = ok(await call(restarted, "continue_verification", run_id=run_id))
    assert resumed["status"] == "needs_confirmation"


@pytest.mark.parametrize("tool", ["continue_verification", "get_verification_result"])
async def test_tools_respect_the_run_state(tool: str, root: Path) -> None:
    api = api_transport(Backend(root))
    run_id = (await start(api))["run_id"]  # needs_confirmation

    text = error_text(await call(api, tool, run_id=run_id))

    if tool == "continue_verification":
        assert text.startswith("not_ready: The run is needs_confirmation; nothing was started.")
        assert not any(r.endswith(("/verify", "/retry")) for r in api.requests)
    else:
        assert text.startswith("not_completed: ")
    assert "get_verification_status" in text or "Never choose" in text


async def test_confirming_twice_is_refused(root: Path) -> None:
    backend = Backend(root)
    api = api_transport(backend)
    run_id = (await start(api))["run_id"]
    skip_all = [{"index": 0, "action": "skip"}, {"index": 2, "action": "skip"}]
    ok(await call(api, "confirm_places", run_id=run_id, decisions=skip_all))

    text = error_text(await call(api, "confirm_places", run_id=run_id, decisions=skip_all))

    assert text.startswith("already_confirmed: ") and "get_verification_status" in text


async def test_tool_errors_do_not_leak_internal_details(root: Path) -> None:
    secret = "sk-test-secret-key"
    llm = ScriptedLLM(
        fail={"extraction": LLMAPIError(f"bad key {secret} at /srv/x", status_code=401)}
    )
    api = api_transport(Backend(root, llm=llm))

    started = await start(api)

    assert secret not in str(started) and "/srv/x" not in str(started)


# --- Place information across run states -----------------------------------------------


async def test_no_places_while_preparing(root: Path) -> None:
    api = api_transport(Backend(root, start_task=lambda task: None))  # Phase A never runs

    started = await start(api)

    assert started["status"] == "preparing" and started["places"] is None
    assert not any(r.endswith("/places") for r in api.requests)  # not even asked


async def test_no_places_after_a_failure_before_matching(root: Path) -> None:
    llm = ScriptedLLM(fail={"extraction": LLMAPIError("unavailable", status_code=503)})
    api = api_transport(Backend(root, llm=llm))

    started = await start(api)

    # The API answers not_ready (no places file): "not available", not an error.
    assert started["status"] == "failed" and started["places"] is None
    assert api.requests[-1].endswith("/places")


async def test_places_while_verifying_and_after_an_interruption(root: Path) -> None:
    backend = Backend(root)
    api = api_transport(backend)
    run_id = (await start(api))["run_id"]
    skip_all = [{"index": 0, "action": "skip"}, {"index": 2, "action": "skip"}]
    ok(await call(api, "confirm_places", run_id=run_id, decisions=skip_all))
    backend.runs.start_task = lambda task: None  # Phase B starts but never runs here
    verifying = ok(await call(api, "continue_verification", run_id=run_id))

    restarted = api_transport(Backend(root))  # a new API process: the phase is gone
    interrupted = ok(await call(restarted, "get_verification_status", run_id=run_id))

    assert verifying["status"] == "verifying" and interrupted["status"] == "interrupted"
    expected = [
        ("Lello Bookshop", "skipped", None, None),
        ("Torre dos Clérigos", "matched_automatically", "node/2", "https://torre.example/"),
        ("Majestic Café", "skipped", None, None),
    ]
    assert outcomes(verifying) == outcomes(interrupted) == expected


class FailingPlaces(httpx.AsyncBaseTransport):
    """The real API, except that /places fails with the given answer."""

    def __init__(self, inner: httpx.AsyncBaseTransport, response: httpx.Response) -> None:
        self.inner, self.response = inner, response

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/places"):
            return self.response
        return await self.inner.handle_async_request(request)


@pytest.mark.parametrize(
    ("response", "code"),
    [
        (
            httpx.Response(500, json={"error": {"code": "run_corrupt", "message": "Bad."}}),
            "run_corrupt",
        ),
        (httpx.Response(502, text="Bad Gateway"), "api_error"),
    ],
)
async def test_place_errors_other_than_not_ready_are_not_hidden(
    response: httpx.Response, code: str, root: Path
) -> None:
    api = api_transport(Backend(root))
    run_id = (await start(api))["run_id"]

    result = await call(FailingPlaces(api, response), "get_verification_status", run_id=run_id)

    assert error_text(result).startswith(f"{code}: ")


async def test_status_and_results_make_no_website_or_place_requests(root: Path) -> None:
    backend = Backend(root)
    backend.fake_search.results.update(
        {
            "Lello Bookshop": [LELLO.model_copy(update={"name": "Lello Bookshop"})],
            "Majestic Café": SEARCH_RESULTS["Majestic Café"][:1],
        }
    )
    api = api_transport(backend)
    run_id = (await start(api))["run_id"]
    assert backend.sites.requests == []  # matching places fetches no website
    ok(await call(api, "continue_verification", run_id=run_id))
    fetched = list(backend.sites.requests)
    searches = list(backend.fake_search.calls)

    for tool, args in [
        ("get_verification_status", {}),
        ("get_verification_result", {}),
        ("get_verification_result", {"format": "report"}),
    ]:
        ok(await call(api, tool, run_id=run_id, **args))

    assert backend.sites.requests == fetched and backend.fake_search.calls == searches
    assert all(" /api/" in r for r in api.requests)


# --- HTTP failures of official websites ------------------------------------------------


class Refusing(Sites):
    """The fake websites, except that one host answers every page with `status`."""

    def __init__(self, host: str, status: int) -> None:
        super().__init__()
        self.host, self.status = host, status

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == self.host and request.url.path != "/robots.txt":
            self.requests.append(str(request.url))
            return httpx.Response(self.status, text="<html>refused</html>")
        return super().handler(request)


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        (403, "Not verified: the website refused access (HTTP 403)."),
        (404, "Not verified: the website reported that the page was not found (HTTP 404)."),
        (503, "Not verified: the website reported a server error (HTTP 503)."),
    ],
)
async def test_http_failures_are_explained_with_their_status(
    status: int, reason: str, root: Path
) -> None:
    backend = Backend(root)
    backend.services.fetcher_factory = Refusing("torre.example", status)
    api = api_transport(backend)
    run_id = (await start(api))["run_id"]
    skip_all = [{"index": 0, "action": "skip"}, {"index": 2, "action": "skip"}]
    ok(await call(api, "confirm_places", run_id=run_id, decisions=skip_all))
    ok(await call(api, "continue_verification", run_id=run_id))

    result = ok(await call(api, "get_verification_result", run_id=run_id))

    torre = [c for c in result["claims"] if c["place_name"] == "Torre dos Clérigos"]
    assert torre and all(c["outcome"] == "Not Verified" for c in torre)
    assert all(c["verdict"] is None and c["evidence"] == [] for c in torre)
    assert {c["reason"] for c in torre} == {reason}
    # The place and website that were tried are visible, and nothing is guessed.
    [place] = [p for p in result["places"] if p["place_name"] == "Torre dos Clérigos"]
    assert (place["provider_id"], place["website"]) == ("node/2", "https://torre.example/")
    assert "bot" not in str(result).lower()
