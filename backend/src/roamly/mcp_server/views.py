"""Compact views of the Roamly API's responses for MCP clients.

API responses are parsed with the API's own response models (`roamly.web.schemas`), so
the MCP server reads exactly what the browser reads, and are then reduced to what a
model needs: no guide text, highlighting segments, or layout data, but every verdict,
explanation, evidence quote, source URL, and reason for uncertainty.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from roamly.domain import ClaimType
from roamly.places import AreaCheck
from roamly.places_confirm import MatchHint
from roamly.verification import FactVerdict
from roamly.web.schemas import (
    CandidateView,
    PlacesResponse,
    PlaceView,
    ResultsResponse,
    RunStatus,
    RunStatusResponse,
    SearchResponse,
    SummaryView,
)

# --- Places ------------------------------------------------------------------------------


class Candidate(BaseModel):
    """A place the user may choose. Send `provider_id` and `search_name` back unchanged."""

    provider_id: str
    search_name: str | None = Field(
        description="The search_place name this candidate came from; null for the "
        "candidates found automatically. Pass it unchanged in confirm_places."
    )
    name: str
    display_name: str
    category: str | None
    area: AreaCheck = Field(description="Whether the candidate lies inside the destination.")
    website: str | None = Field(description="Official website if safe to open, else null.")


class PendingPlace(BaseModel):
    """A place Roamly could not match on its own: the user must choose or skip it."""

    index: int
    place_name: str
    claim_ids: list[str]
    reason: str = Field(description="Why it was not matched automatically.")
    hint: MatchHint | None
    candidates: list[Candidate]


class PlaceOutcome(BaseModel):
    """How one place of the guide was settled, and which place's website is checked."""

    index: int
    place_name: str = Field(description="The place as named in the guide.")
    claim_ids: list[str]
    outcome: Literal["matched_automatically", "chosen_by_user", "skipped", "needs_confirmation"]
    provider_id: str | None = Field(
        description="The OpenStreetMap object checked (e.g. way/5013364); null if none."
    )
    display_name: str | None = Field(description="Name and address of that object.")
    website: str | None = Field(
        description="Its official website as recorded in OpenStreetMap, if it is a safe "
        "http(s) URL; null if none is recorded."
    )


# --- Runs --------------------------------------------------------------------------------


class RunView(BaseModel):
    """Where a run stands and what to do next."""

    run_id: str
    status: RunStatus
    phase: str
    step: str | None = Field(description='Progress, e.g. "2/7 Resolving places".')
    message: str | None
    error: str | None = Field(description="Why the run failed (safe, short), if it did.")
    destination: str
    summary: SummaryView | None = Field(description="Outcome counts once completed.")
    places_to_confirm: list[PendingPlace] | None = Field(
        default=None, description="Only while the status is needs_confirmation."
    )
    places: list[PlaceOutcome] | None = Field(
        default=None,
        description="Every place of the guide and how it was settled, once Roamly has "
        "matched the places; null before that (e.g. while preparing).",
    )
    searches_used: int
    search_limit: int
    web_url: str = Field(
        description="This run in the Roamly web app, where the user can also review places "
        "(when the web app is served at the configured API address, as with Docker)."
    )
    next_step: str


class SearchView(BaseModel):
    run_id: str
    index: int
    name: str
    repeated: bool = Field(description="This name was already searched; results are reused.")
    hint: MatchHint | None
    candidates: list[Candidate]
    searches_used: int
    search_limit: int
    next_step: str


# --- Results -----------------------------------------------------------------------------


class EvidenceQuote(BaseModel):
    quote: str = Field(description="Verbatim text from the official website.")
    source_url: str | None
    cited: bool = Field(description="The verdict relies on this quote.")


class ClaimResult(BaseModel):
    claim_id: str
    place_name: str
    claim_type: ClaimType
    guide_excerpt: str = Field(description="The guide's own words.")
    statement: str = Field(description="The checked statement, normalized.")
    scope: list[str]
    outcome: str = Field(
        description="Supported, Contradicted, Unable to Verify, Not Verified, or "
        "Verification Failed."
    )
    verdict: FactVerdict | None
    explanation: str | None
    reason: str | None = Field(description="Why there is no verdict or no evidence.")
    checked_url: str | None
    retrieved_at: datetime | None
    evidence: list[EvidenceQuote]


class ResultView(BaseModel):
    run_id: str
    format: str
    destination: str
    summary: SummaryView
    retrieved_from: datetime | None = None
    retrieved_to: datetime | None = None
    places: list[PlaceOutcome] | None = Field(
        default=None, description="The places checked, with their official websites."
    )
    claims: list[ClaimResult] | None = None
    report_markdown: str | None = None
    notes: list[str]


RESULT_NOTES = [
    "Unable to Verify means the official websites did not give enough evidence; it does "
    "not mean the claim is false.",
    "Not Verified means the claim could not be checked (no confirmed place or no readable "
    "official page); Verification Failed means the check itself failed.",
    "Evidence quotes are verbatim and may be in the website's language. Facts such as "
    "opening hours can change; check the source before travelling.",
]


# --- Conversions -------------------------------------------------------------------------


def run_view(
    status: RunStatusResponse,
    web_url: str,
    places: PlacesResponse | None = None,
) -> RunView:
    view = RunView(
        run_id=status.run_id,
        status=status.status,
        phase=status.phase,
        step=_step(status),
        message=status.message,
        error=status.error,
        destination=status.destination,
        summary=status.summary,
        searches_used=status.searches_used,
        search_limit=status.search_limit,
        web_url=web_url,
        next_step=next_step(status.status),
    )
    if places is not None:
        view.places = place_outcomes(places)
        if status.status == "needs_confirmation":
            view.places_to_confirm = [
                _pending(p) for p in places.places if p.needs_confirmation and p.decision is None
            ]
    return view


def place_outcomes(places: PlacesResponse) -> list[PlaceOutcome]:
    return [_outcome(p) for p in places.places]


def search_view(run_id: str, search: SearchResponse) -> SearchView:
    return SearchView(
        run_id=run_id,
        index=search.index,
        name=search.name,
        repeated=search.repeated,
        hint=search.hint,
        candidates=[_candidate(c, search.name) for c in search.candidates],
        searches_used=search.searches_used,
        search_limit=search.search_limit,
        next_step=(
            "Show these candidates to the user. Confirm only what the user chooses, "
            f'with search_name "{search.name}" for a candidate from this search.'
            if search.candidates
            else "No candidates. Ask the user for another name to search, or to skip this place."
        ),
    )


def summary_result(results: ResultsResponse, places: PlacesResponse | None) -> ResultView:
    return ResultView(
        run_id=results.run_id,
        format="summary",
        destination=results.destination,
        summary=results.summary,
        places=place_outcomes(places) if places is not None else None,
        retrieved_from=results.retrieved_from,
        retrieved_to=results.retrieved_to,
        claims=[
            ClaimResult(
                claim_id=c.claim_id,
                place_name=c.place_name,
                claim_type=c.claim_type,
                guide_excerpt=c.original_excerpt,
                statement=c.normalized_statement,
                scope=c.scope,
                outcome=c.label,
                verdict=c.verdict,
                explanation=c.explanation,
                reason=c.reason_text,
                checked_url=c.checked_url,
                retrieved_at=c.retrieved_at,
                evidence=[
                    EvidenceQuote(quote=e.excerpt, source_url=e.source_url, cited=e.cited)
                    for e in c.evidence
                ],
            )
            for c in results.claims
        ],
        notes=RESULT_NOTES,
    )


def report_result(
    run_id: str,
    status: RunStatusResponse,
    summary: SummaryView,
    markdown: str,
    places: PlacesResponse | None,
) -> ResultView:
    return ResultView(
        run_id=run_id,
        format="report",
        destination=status.destination,
        summary=summary,
        places=place_outcomes(places) if places is not None else None,
        report_markdown=markdown,
        notes=RESULT_NOTES,
    )


def next_step(status: RunStatus) -> str:
    return {
        "preparing": "Roamly is reading the guide and matching places. Call "
        "get_verification_status again in a little while.",
        "needs_confirmation": "Show places_to_confirm and their candidates to the user and "
        "ask them to choose one candidate or to skip each place. If none fits, search_place "
        "with a name the user gives. Then call confirm_places with the user's own decisions. "
        "Never choose for the user.",
        "ready_to_verify": "Ask the user before calling continue_verification: it fetches "
        "the official websites and makes paid LLM calls.",
        "verifying": "Roamly is checking the official websites. Call "
        "get_verification_status again in a little while.",
        "completed": "Call get_verification_result for the outcomes and evidence.",
        "failed": "See error. With the user's agreement, continue_verification retries from "
        "where the run stopped (this can make paid LLM calls).",
        "interrupted": "The Roamly API stopped while this run was working. With the user's "
        "agreement, continue_verification resumes it (this can make paid LLM calls).",
    }[status]


def _step(status: RunStatusResponse) -> str | None:
    if status.step is None:
        return None
    return f"{status.step}/{status.total_steps} {status.step_title or ''}".strip()


def _candidate(candidate: CandidateView, search_name: str | None) -> Candidate:
    return Candidate(
        provider_id=candidate.provider_id,
        search_name=search_name,
        name=candidate.name,
        display_name=candidate.display_name,
        category=candidate.category,
        area=candidate.area,
        website=candidate.website_url,
    )


def _pending(place: PlaceView) -> PendingPlace:
    candidates = [_candidate(c, None) for c in place.candidates]
    for search in place.searches:
        candidates += [_candidate(c, search.name) for c in search.candidates]
    return PendingPlace(
        index=place.index,
        place_name=place.place_name,
        claim_ids=place.claim_ids,
        reason=place.reason,
        hint=place.hint,
        candidates=candidates,
    )


def _outcome(place: PlaceView) -> PlaceOutcome:
    """Only what the API reports: `resolved_place` is the place it checks, if any."""
    if not place.needs_confirmation:
        outcome = "matched_automatically"
    elif place.decision == "chosen":
        outcome = "chosen_by_user"
    elif place.decision == "skipped":
        outcome = "skipped"
    else:
        outcome = "needs_confirmation"
    resolved = place.resolved_place
    return PlaceOutcome(
        index=place.index,
        place_name=place.place_name,
        claim_ids=place.claim_ids,
        outcome=outcome,
        provider_id=resolved.provider_id if resolved else None,
        display_name=resolved.display_name if resolved else None,
        website=resolved.website_url if resolved else None,
    )
