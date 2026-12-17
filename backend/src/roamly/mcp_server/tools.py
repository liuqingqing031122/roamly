"""The six MCP tools: thin calls to the Roamly web API, with compact results.

Each tool makes one to three HTTP requests to the API and never runs the pipeline:
the API validates every input again, owns the run state and locks, and decides what
a run may do next. Tools add only what an MCP client needs: run-id checks before any
request, compact views, errors as `isError` results with a next step, and plain
statements of which calls reach external services or a paid LLM.

Annotations are hints for clients, not a safeguard: costs are bounded by the API
(guide length, search limits, opt-in agent mode) and by the user approving tool calls.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from roamly.mcp_server.client import RoamlyAPIError, RoamlyClient
from roamly.mcp_server.views import (
    ResultView,
    RunView,
    SearchView,
    next_step,
    report_result,
    run_view,
    search_view,
    summary_result,
)
from roamly.web.runs import RUN_ID_PATTERN
from roamly.web.schemas import (
    MAX_DECISIONS,
    MAX_GUIDE_CHARS,
    MAX_NAME_CHARS,
    PlacesResponse,
    ResultsResponse,
    RunStatus,
    RunStatusResponse,
    SearchResponse,
)

RunId = Annotated[
    str,
    Field(
        description="The run_id returned by start_verification, e.g. 20261215-093000-a1b2c3.",
        pattern=RUN_ID_PATTERN.pattern.replace(r"\A", "^").replace(r"\Z", "$"),
    ),
]
PlaceIndex = Annotated[
    int, Field(ge=0, description="The place's index, as listed in places_to_confirm.")
]


class PlaceDecision(BaseModel):
    """The user's decision for one place (the API checks every field again).

    Unknown fields are refused, as by the API's `Decision`: a client can never send
    candidate data or a website, only references to candidates the API saved.
    """

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0, description="The place's index from places_to_confirm.")
    action: Literal["choose", "skip"] = Field(
        description='"choose" a listed candidate, or "skip" the place (its claims are '
        "then Not Verified)."
    )
    provider_id: str | None = Field(
        default=None,
        max_length=MAX_NAME_CHARS,
        description="For choose: the candidate's provider_id, exactly as listed.",
    )
    search_name: str | None = Field(
        default=None,
        max_length=MAX_NAME_CHARS,
        description="For choose: the candidate's search_name, exactly as listed (null for "
        "the automatically found candidates).",
    )


# Next steps for the API's error codes; the API's own message is always shown first.
_STATE = "Call get_verification_status to see what the run needs now."
_DECIDE = (
    "Ask the user again and send one decision per place in places_to_confirm, with "
    "provider_id and search_name exactly as listed."
)
GUIDANCE: dict[str, str] = {
    "run_not_found": "Use a run_id returned by start_verification on this Roamly API.",
    "not_configured": "Nothing was run. The Roamly API's settings (its .env file) must be "
    "completed and the API restarted.",
    "run_busy": "The run is working. Call get_verification_status in a little while.",
    "not_ready": _STATE,
    "not_confirming": _STATE,
    "already_confirmed": _STATE,
    "not_completed": _STATE,
    "not_failed": _STATE,
    "incomplete_confirmation": _DECIDE,
    "duplicate_decision": _DECIDE,
    "unknown_place": _DECIDE,
    "unknown_candidate": _DECIDE,
    "unknown_search": _DECIDE,
    "place_already_resolved": _DECIDE,
    "place_not_found": _DECIDE,
    "invalid_confirmation": _DECIDE,
    "search_limit": "No more searches for this run: the user can choose a listed "
    "candidate or skip the place.",
    "search_failed": "The place search failed. Try again later, or let the user choose a "
    "listed candidate or skip the place.",
    "invalid_request": "Correct the input and try again.",
}


@contextmanager
def tool_errors() -> Iterator[None]:
    """Expected failures become `isError` results: code, safe message, next step."""
    try:
        yield
    except RoamlyAPIError as exc:
        guidance = GUIDANCE.get(exc.code)
        text = f"{exc.code}: {exc.message}" + (f" {guidance}" if guidance else "")
        raise ToolError(text) from None


def parse[ModelT: BaseModel](model: type[ModelT], data: dict[str, Any]) -> ModelT:
    try:
        return model.model_validate(data)
    except ValidationError:
        raise ToolError(
            "invalid_response: The Roamly API answered with an unexpected response. "
            "Check that ROAMLY_API_URL points to a Roamly API of the same version."
        ) from None


def check_run_id(run_id: str) -> str:
    """Refuses malformed ids before any request (the API checks them again)."""
    if not RUN_ID_PATTERN.match(run_id):
        raise ToolError(
            "invalid_run_id: A run_id looks like 20261215-093000-a1b2c3. Use one returned "
            "by start_verification."
        )
    return run_id


def _client(ctx: Context) -> RoamlyClient:
    return ctx.request_context.lifespan_context.client


async def _places(client: RoamlyClient, run_id: str, status: RunStatus) -> PlacesResponse | None:
    """The run's places, or None if the API has not matched them yet.

    Only the API's `not_ready` answer (no places file yet, e.g. a run that failed while
    extracting claims) means "not available"; every other error is raised as usual.
    """
    if status == "preparing":
        return None  # the API refuses places while a run is preparing
    try:
        return parse(PlacesResponse, await client.get_json(f"/api/runs/{run_id}/places"))
    except RoamlyAPIError as exc:
        if exc.code == "not_ready":
            return None
        raise


async def _run_view(client: RoamlyClient, run_id: str) -> RunView:
    status = parse(RunStatusResponse, await client.get_json(f"/api/runs/{run_id}"))
    places = await _places(client, run_id, status.status)
    web_url = f"{client.api_url}/runs/{run_id}"
    return run_view(status, web_url, places)


# --- Annotations -------------------------------------------------------------------------

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)


def _changes(*, external: bool) -> ToolAnnotations:
    return ToolAnnotations(
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=external,
    )


# --- Tools -------------------------------------------------------------------------------


def register_tools(server: MCPServer[Any]) -> None:
    """Add the six Roamly tools to `server` (whose lifespan provides `AppContext`)."""

    @server.tool(
        title="Start a Roamly verification",
        annotations=_changes(external=True),
        description=(
            "Start checking a travel guide's opening hours, closures, and reservation rules "
            "against official websites. COST: makes a paid LLM call (claim extraction) and "
            "OpenStreetMap Nominatim place searches; ask the user first. Returns at once; "
            "the work continues in the Roamly app. Then follow next_step: poll "
            "get_verification_status, and if places need confirmation, let the user decide."
        ),
    )
    async def start_verification(
        guide_text: Annotated[
            str,
            Field(
                min_length=1,
                max_length=MAX_GUIDE_CHARS,
                description="The guide text, exactly as the user gave it.",
            ),
        ],
        destination: Annotated[
            str,
            Field(
                min_length=1,
                max_length=MAX_NAME_CHARS,
                description='Where the guide is about, one line, e.g. "Porto, Portugal".',
            ),
        ],
        ctx: Context,
    ) -> RunView:
        client = _client(ctx)
        with tool_errors():
            created = await client.post_json(
                "/api/runs", {"guide_text": guide_text, "destination": destination}
            )
            run_id = check_run_id(str(created.get("run_id", "")))
            return await _run_view(client, run_id)

    @server.tool(
        title="Get Roamly run status",
        annotations=READ_ONLY,
        description=(
            "Read a run's progress from the local Roamly app (no external requests, no cost). "
            "While the status is needs_confirmation, places_to_confirm lists the places Roamly "
            "could not match, with their candidates: show them to the user and let the user "
            "decide. next_step says what to do."
        ),
    )
    async def get_verification_status(run_id: RunId, ctx: Context) -> RunView:
        with tool_errors():
            return await _run_view(_client(ctx), check_run_id(run_id))

    @server.tool(
        title="Search another place name",
        annotations=_changes(external=True),
        description=(
            "Search OpenStreetMap Nominatim for more candidates for one place that needs "
            "confirmation, under a name the user suggests (no LLM cost). Each run allows a "
            "limited number of searches. The results only list candidates: nothing is chosen."
        ),
    )
    async def search_place(
        run_id: RunId,
        index: PlaceIndex,
        name: Annotated[
            str,
            Field(
                min_length=1,
                max_length=MAX_NAME_CHARS,
                description="The name to search, one line, preferably from the user.",
            ),
        ],
        ctx: Context,
    ) -> SearchView:
        run_id = check_run_id(run_id)
        with tool_errors():
            data = await _client(ctx).post_json(
                f"/api/runs/{run_id}/places/{index}/search", {"name": name}
            )
            return search_view(run_id, parse(SearchResponse, data))

    @server.tool(
        title="Confirm places (user's decisions)",
        annotations=_changes(external=False),
        description=(
            "Record the USER's decision for every place in places_to_confirm: choose one "
            "listed candidate (provider_id and search_name exactly as listed) or skip it. "
            "Only send decisions the user made explicitly in this conversation; never choose "
            "or skip on the user's behalf, even if one candidate looks obvious. The decisions "
            "are final for this run. No cost; verification starts only with "
            "continue_verification."
        ),
    )
    async def confirm_places(
        run_id: RunId,
        decisions: Annotated[
            list[PlaceDecision],
            Field(
                min_length=1,
                max_length=MAX_DECISIONS,
                description="One decision per place in places_to_confirm, as the user made it.",
            ),
        ],
        ctx: Context,
    ) -> RunView:
        run_id = check_run_id(run_id)
        client = _client(ctx)
        body = {"decisions": [d.model_dump(exclude_none=True) for d in decisions]}
        with tool_errors():
            await client.put_json(f"/api/runs/{run_id}/confirmation", body)
            return await _run_view(client, run_id)

    @server.tool(
        title="Run or resume Roamly verification",
        annotations=_changes(external=True),
        description=(
            "Verify a run whose places are settled (status ready_to_verify), or resume one that "
            "failed or was interrupted. COST: fetches the official websites and makes several "
            "paid LLM calls; ask the user first. Returns at once; poll get_verification_status."
        ),
    )
    async def continue_verification(run_id: RunId, ctx: Context) -> RunView:
        run_id = check_run_id(run_id)
        client = _client(ctx)
        with tool_errors():
            status = parse(RunStatusResponse, await client.get_json(f"/api/runs/{run_id}"))
            if status.status == "ready_to_verify":
                await client.post_json(f"/api/runs/{run_id}/verify")
            elif status.status in ("failed", "interrupted"):
                await client.post_json(f"/api/runs/{run_id}/retry")
            else:
                raise ToolError(
                    f"not_ready: The run is {status.status}; nothing was started. "
                    + next_step(status.status)
                )
            return await _run_view(client, run_id)

    @server.tool(
        title="Get Roamly results",
        annotations=READ_ONLY,
        description=(
            "Read the results of a completed run (no external requests, no cost). "
            'format "summary": each claim with its outcome, explanation, verbatim evidence '
            'quotes, and source URLs. format "report": the Markdown report. Present outcomes '
            "with their evidence and sources; Unable to Verify is not a contradiction."
        ),
    )
    async def get_verification_result(
        run_id: RunId,
        ctx: Context,
        format: Annotated[
            Literal["summary", "report"],
            Field(description='"summary" (structured, default) or "report" (Markdown).'),
        ] = "summary",
    ) -> ResultView:
        run_id = check_run_id(run_id)
        client = _client(ctx)
        with tool_errors():
            if format == "summary":
                data = await client.get_json(f"/api/runs/{run_id}/results")
                results = parse(ResultsResponse, data)
                return summary_result(results, await _places(client, run_id, "completed"))
            markdown = await client.get_text(f"/api/runs/{run_id}/report.md")
            status = parse(RunStatusResponse, await client.get_json(f"/api/runs/{run_id}"))
            if status.summary is None:  # the run changed between the two requests
                raise ToolError("not_completed: This run has not completed. " + _STATE)
            places = await _places(client, run_id, status.status)
            return report_result(run_id, status, status.summary, markdown, places)
