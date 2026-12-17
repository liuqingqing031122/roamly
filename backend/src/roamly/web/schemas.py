"""Request and response models of the web API (M6.1).

Requests forbid unknown fields, so a client cannot send candidate objects, website
URLs, or paths. Responses are views made for the browser: they never contain raw
errors, rejected LLM output, API keys, or fetched page text.
"""

import re
from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from roamly.cli import MAX_SOURCE_CHARS
from roamly.domain import ClaimType
from roamly.places import AreaCheck, ResolutionReason, ResolutionStatus
from roamly.places_confirm import MatchHint
from roamly.translation import LanguageCode, TranslationStatus
from roamly.verification import FactVerdict, VerificationStatus

MAX_GUIDE_CHARS = MAX_SOURCE_CHARS  # the same limit as `roamly-extract`
MAX_NAME_CHARS = 200
MAX_DECISIONS = 100

RunStatus = Literal[
    "preparing",
    "needs_confirmation",
    "ready_to_verify",
    "verifying",
    "completed",
    "failed",
    "interrupted",
]
RunPhase = Literal["prepare", "verify"]

_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def _single_line(value: str, field: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError(f"{field} must not be empty")
    if "\n" in value or "\r" in value or _CONTROL.search(value):
        raise ValueError(f"{field} must be a single line of text")
    if len(value) > MAX_NAME_CHARS:
        raise ValueError(f"{field} must be at most {MAX_NAME_CHARS} characters")
    return value


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- Requests -------------------------------------------------------------------


class CreateRunRequest(_Request):
    guide_text: str
    destination: str

    @field_validator("guide_text")
    @classmethod
    def check_guide(cls, value: str) -> str:
        # Line endings as in a text file read by the CLI.
        text = value.replace("\r\n", "\n").replace("\r", "\n")
        if not text.strip():
            raise ValueError("The guide text must not be empty")
        if len(text) > MAX_GUIDE_CHARS:
            raise ValueError(
                f"The guide text is too long: {len(text):,} characters "
                f"(maximum {MAX_GUIDE_CHARS:,})"
            )
        if _CONTROL.search(text.replace("\t", " ")):
            raise ValueError("The guide text contains control characters")
        return text

    @field_validator("destination")
    @classmethod
    def check_destination(cls, value: str) -> str:
        return _single_line(value, "The destination")


class SearchRequest(_Request):
    name: str

    @field_validator("name")
    @classmethod
    def check_name(cls, value: str) -> str:
        return _single_line(value, "The search name")


class Decision(_Request):
    """A person's decision for one place, by reference only (never candidate data)."""

    index: int = Field(ge=0)
    action: Literal["choose", "skip"]
    provider_id: str | None = Field(default=None, min_length=1, max_length=MAX_NAME_CHARS)
    # The manual search the candidate came from; None for the original candidates.
    search_name: str | None = None

    @field_validator("search_name")
    @classmethod
    def check_search_name(cls, value: str | None) -> str | None:
        return None if value is None else _single_line(value, "The search name")

    @model_validator(mode="after")
    def check_action(self) -> Self:
        if self.action == "choose" and self.provider_id is None:
            raise ValueError("A 'choose' decision needs a provider_id")
        if self.action == "skip" and (self.provider_id or self.search_name):
            raise ValueError("A 'skip' decision takes no provider_id or search_name")
        return self


class ConfirmationRequest(_Request):
    decisions: list[Decision] = Field(max_length=MAX_DECISIONS)


class TranslationRequest(_Request):
    language: LanguageCode


# --- Responses ------------------------------------------------------------------


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody


class CreateRunResponse(BaseModel):
    run_id: str
    status: RunStatus


class SummaryView(BaseModel):
    total: int
    supported: int
    contradicted: int
    unable_to_verify: int
    not_verified: int
    verification_failed: int
    # Claims with a verdict; Not Verified and Verification Failed are not counted.
    completed_checks: int


class RunStatusResponse(BaseModel):
    run_id: str
    status: RunStatus
    phase: RunPhase
    step: int | None
    total_steps: int
    step_title: str | None
    message: str | None
    destination: str
    created_at: datetime
    updated_at: datetime
    error: str | None
    summary: SummaryView | None
    searches_used: int
    search_limit: int


class CandidateView(BaseModel):
    provider_id: str
    name: str
    display_name: str
    category: str | None
    area: AreaCheck
    # The website as recorded for the place, as plain text (it may lack a scheme).
    website: str | None
    # A link the browser may open: `website` if it is a safe, public http(s) URL, else
    # None. Neither field is ever read back from a client or used for fetching.
    website_url: str | None


class SearchView(BaseModel):
    name: str
    hint: MatchHint | None
    candidates: list[CandidateView]


class PlaceView(BaseModel):
    index: int
    place_name: str
    claim_ids: list[str]
    status: ResolutionStatus
    reason: ResolutionReason
    needs_confirmation: bool
    hint: MatchHint | None
    candidates: list[CandidateView]
    searches: list[SearchView]
    # After confirmation: "chosen" (with the provider id) or "skipped".
    decision: Literal["chosen", "skipped"] | None
    selected_provider_id: str | None
    # The place whose website is checked: the automatic match, or the person's choice
    # once confirmed; None while undecided, after a skip, or if no place was found.
    resolved_place: CandidateView | None = None


class PlacesResponse(BaseModel):
    run_id: str
    destination: str
    editable: bool
    places: list[PlaceView]
    searches_used: int
    search_limit: int


class SearchResponse(BaseModel):
    index: int
    name: str
    # The same name (after normalization) was already searched for this place, so the
    # cached result is shown again.
    repeated: bool
    hint: MatchHint | None
    candidates: list[CandidateView]
    searches_used: int
    search_limit: int


class ConfirmationResponse(BaseModel):
    run_id: str
    status: RunStatus
    places: list[PlaceView]


class AnchorView(BaseModel):
    """Where a claim's excerpt is in the guide: [start, end) in Unicode code points.

    Only the first occurrence is anchored; `occurrences` counts all of them.
    """

    start: int
    end: int
    occurrences: int


class SegmentView(BaseModel):
    """A consecutive piece of the guide; the segments cover the whole text in order.

    `claim_ids` lists every claim whose anchor covers the piece (empty for plain text),
    so overlapping excerpts become pieces shared by several claims.
    """

    start: int
    end: int
    text: str
    claim_ids: list[str]


class EvidenceView(BaseModel):
    evidence_id: str
    excerpt: str  # verbatim, in the website's language
    source_url: str | None  # None unless a safe http(s) URL
    retrieved_at: datetime
    cited: bool  # the verdict relies on it


class ClaimResultView(BaseModel):
    claim_id: str
    place_name: str
    claim_type: ClaimType
    original_excerpt: str
    normalized_statement: str
    scope: list[str]
    label: str  # Supported, Contradicted, Unable to Verify, Not Verified, Verification Failed
    status: VerificationStatus
    verdict: FactVerdict | None
    explanation: str | None  # the M4 explanation, only for completed checks
    reason_text: str | None  # why there is no verdict, or why nothing was found
    evidence: list[EvidenceView]
    checked_url: str | None  # the official page that was checked, if safe
    retrieved_at: datetime | None
    anchor: AnchorView | None


class ResultsResponse(BaseModel):
    run_id: str
    destination: str
    guide_text: str
    summary: SummaryView
    retrieved_from: datetime | None
    retrieved_to: datetime | None
    claims: list[ClaimResultView]
    segments: list[SegmentView]


class TranslationItemView(BaseModel):
    """A translation of one shown text, for reading only; the original is unchanged.

    Ids: "<claim_id>/explanation", "<claim_id>/reason", "<claim_id>/evidence/<evidence_id>".
    """

    id: str
    status: TranslationStatus
    text: str | None  # only when status is "translated"


class TranslationResponse(BaseModel):
    run_id: str
    language: LanguageCode
    items: list[TranslationItemView]
