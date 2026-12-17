"""Claim-level evidence extraction from fetched official-website text (M3.2).

For every fetched page, the LLM selects excerpts relevant to each of the page's
claims; deterministic code then keeps only excerpts that occur in the page text
(whitespace-equivalent, as in claim extraction), belong to a claim of that page, and
are not duplicates. Everything rejected is recorded as an `EvidenceIssue`.

This step finds candidate evidence only. `found` means relevant passages exist, not
that the claim is true; verification is M4.

Long pages are split into overlapping chunks on line boundaries, one LLM call each,
so no part of the text is silently dropped.

Multi-page retrieval (Phase 1, `extract_evidence_retrieved`): for each claim, every
fetched page of its place (homepage and linked pages) is split into evidence chunks,
the top-k chunks for the claim are retrieved (BM25), and one LLM call with the same
prompt selects excerpts from those chunks only. Each excerpt must occur in one
retrieved chunk, and its evidence points to that chunk's page.
"""

import hashlib
import json
import logging
import os
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import AwareDatetime, BaseModel, ValidationError, model_validator

from roamly.agent_models import AgentTrace
from roamly.chunking import Chunk, chunk_page
from roamly.domain import Claim, Evidence
from roamly.evidence_prompt import (
    EVIDENCE_PROMPT_VERSION,
    EVIDENCE_SYSTEM_PROMPT,
    build_evidence_user_prompt,
)
from roamly.extraction import find_excerpt
from roamly.llm import LLMClient, LLMError
from roamly.retrieval import (
    Query,
    RetrievalSettings,
    RetrievalTrace,
    Retriever,
    ScoredChunk,
    build_query,
    create_retriever,
    trace_of,
)
from roamly.web_fetch import FetchReason, SourcePage, SourceType

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path(".roamly_cache/evidence")
# Same bound per LLM call as claim extraction.
MAX_CHUNK_CHARS = 30_000
# Text repeated at the start of the next chunk, so passages at a boundary are seen whole.
CHUNK_OVERLAP_CHARS = 1_000
MAX_EXCERPTS_PER_CLAIM = 5
CACHE_FORMAT_VERSION = 1


# --- LLM output (untrusted) -----------------------------------------------------


class ExtractedEvidence(BaseModel):
    """Excerpts the LLM selected for one claim, before validation."""

    claim_id: str
    excerpts: list[str]


class ExtractedEvidenceList(BaseModel):
    """Top-level LLM response object for evidence extraction."""

    results: list[ExtractedEvidence]


# --- Validated result -----------------------------------------------------------

EvidenceStatus = Literal["found", "none_found", "page_unavailable", "failed"]
EvidenceReason = Literal[
    "no_page",  # page_unavailable: no page lists this claim
    "llm_error",  # failed: an LLM call for the page failed
    "missing_from_response",  # failed: the LLM did not return a result for the claim
]
IssueReason = Literal[
    "unknown_claim_id",  # the claim id is not one of this page's claims
    "excerpt_not_found",  # the excerpt does not occur in the page text
    "duplicate",  # the same passage was already accepted for the claim
    "too_many_excerpts",  # more than MAX_EXCERPTS_PER_CLAIM valid excerpts
]


class ClaimEvidence(BaseModel):
    """The evidence extraction outcome for one claim.

    - found: at least one validated excerpt.
    - none_found: the page was checked and has no valid excerpt for the claim.
    - page_unavailable: there is no fetched page (reason: `no_page` or the page's own
      skip/failure reason, e.g. `robots_disallowed`).
    - failed: extraction did not complete (`llm_error`, `missing_from_response`).
    """

    claim_id: str
    place_name: str
    status: EvidenceStatus
    reason: EvidenceReason | FetchReason | None = None
    # page_unavailable with reason `http_error`: the page's HTTP status (None in files
    # made before it was recorded).
    http_status: int | None = None
    error: str | None = None
    source_type: SourceType | None = None
    source_url: str | None = None  # the page's final URL
    fetched_at: AwareDatetime | None = None
    evidence: list[Evidence] = []
    # Multi-page retrieval only: the pages searched and the chunks retrieved.
    retrieval: RetrievalTrace | None = None
    # Agent mode only: how the agent chose the chunks (or why it fell back).
    agent: AgentTrace | None = None

    @model_validator(mode="after")
    def check_consistency(self) -> Self:
        if (self.status == "found") != bool(self.evidence):
            raise ValueError("Evidence is present if and only if the status is 'found'")
        if (self.reason is None) != (self.status in ("found", "none_found")):
            raise ValueError(f"Status {self.status!r} does not fit reason {self.reason!r}")
        if self.status == "failed" and not self.error:
            raise ValueError("A failed extraction needs an error message")
        return self


class EvidenceIssue(BaseModel):
    """LLM output that was rejected by validation."""

    place_name: str
    claim_id: str
    excerpt: str | None = None
    reason: IssueReason


# --- Chunking -------------------------------------------------------------------


def split_text(
    text: str, max_chars: int = MAX_CHUNK_CHARS, overlap: int = CHUNK_OVERLAP_CHARS
) -> list[str]:
    """Split on line boundaries into chunks of at most `max_chars` characters.

    Consecutive chunks share up to `overlap` characters of whole lines. A single line
    longer than `max_chars` is split by characters.
    """
    if len(text) <= max_chars:
        return [text]
    lines: list[str] = []
    for line in text.split("\n"):
        lines += [line[i : i + max_chars] for i in range(0, len(line), max_chars)] or [""]

    chunks: list[str] = []
    start = 0
    while start < len(lines):
        end, size = start, 0
        while end < len(lines) and size + len(lines[end]) + (end > start) <= max_chars:
            size += len(lines[end]) + (end > start)
            end += 1
        chunks.append("\n".join(lines[start:end]))
        if end >= len(lines):
            break
        # Step back over whole lines for the overlap, but always make progress.
        next_start, kept = end, 0
        while next_start - 1 > start and kept + len(lines[next_start - 1]) + 1 <= overlap:
            next_start -= 1
            kept += len(lines[next_start]) + 1
        start = next_start
    return chunks


# --- Cache ----------------------------------------------------------------------


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EvidenceCache:
    """Stores validated LLM output (`ExtractedEvidenceList`) per prompt, one file each.

    The key covers the prompt version and text, the response schema, the model
    settings, and the full user prompt (claims and page text), so a change to any of
    them is a miss. Validation runs again on every hit.
    """

    def __init__(
        self,
        directory: Path,
        model_settings: Mapping[str, Any],
        *,
        prompt_version: str = EVIDENCE_PROMPT_VERSION,
        system_prompt: str = EVIDENCE_SYSTEM_PROMPT,
    ) -> None:
        self.directory = directory
        self.model_settings = dict(model_settings)
        self.prompt_version = prompt_version
        self.system_prompt = system_prompt
        self.hits = 0  # responses served from this cache

    def key_fields(self, user_prompt: str) -> dict[str, Any]:
        schema = json.dumps(ExtractedEvidenceList.model_json_schema(), sort_keys=True)
        return {
            "cache_format": CACHE_FORMAT_VERSION,
            "prompt_version": self.prompt_version,
            "system_prompt_sha256": _sha256(self.system_prompt),
            "response_schema_sha256": _sha256(schema),
            "model_settings": self.model_settings,
            "user_prompt_sha256": _sha256(user_prompt),
        }

    def path(self, user_prompt: str) -> Path:
        key = _sha256(json.dumps(self.key_fields(user_prompt), sort_keys=True))
        return self.directory / f"{key}.json"

    def get(self, user_prompt: str) -> ExtractedEvidenceList | None:
        path = self.path(user_prompt)
        if not path.exists():
            return None
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            output = ExtractedEvidenceList.model_validate(entry["output"])
        except (OSError, ValueError, KeyError, TypeError, ValidationError) as exc:
            logger.warning("Ignoring unreadable evidence cache entry %s: %s", path.name, exc)
            return None
        self.hits += 1
        return output

    def put(self, user_prompt: str, output: ExtractedEvidenceList) -> None:
        entry = {
            "key_fields": self.key_fields(user_prompt),
            "created_at": datetime.now(UTC).isoformat(),
            "output": output.model_dump(mode="json"),
        }
        self.directory.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=self.directory, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(entry, file, indent=2, ensure_ascii=False)
            os.replace(tmp_name, self.path(user_prompt))
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise


# --- Extraction -----------------------------------------------------------------


def extract_evidence(
    claims: list[Claim],
    pages: list[SourcePage],
    client: LLMClient,
    cache: EvidenceCache | None = None,
) -> tuple[list[ClaimEvidence], list[EvidenceIssue]]:
    """One `ClaimEvidence` per claim (in claim order) and the rejected LLM output.

    An LLM failure affects only the claims of that page; other exceptions propagate.
    """
    page_by_claim: dict[str, SourcePage] = {}
    for page in pages:
        for claim_id in page.claim_ids:
            page_by_claim.setdefault(claim_id, page)

    results: dict[str, ClaimEvidence] = {}
    issues: list[EvidenceIssue] = []
    for page in pages:
        page_claims = [c for c in claims if page_by_claim.get(c.id) is page]
        if not page_claims:
            continue
        if page.status != "fetched" or not page.text:
            for claim in page_claims:
                results[claim.id] = _unavailable(claim, page.reason or "no_page", page)
            continue
        page_results, page_issues = _extract_page(page, page_claims, client, cache)
        results.update(page_results)
        issues += page_issues

    return [results.get(claim.id) or _unavailable(claim, "no_page") for claim in claims], issues


def _unavailable(
    claim: Claim, reason: EvidenceReason | FetchReason, page: SourcePage | None = None
) -> ClaimEvidence:
    """`page_unavailable` for `reason`; with `page`, an HTTP failure keeps its status."""
    http_status = page.http_status if page is not None and reason == "http_error" else None
    return ClaimEvidence(
        claim_id=claim.id,
        place_name=claim.place_name,
        status="page_unavailable",
        reason=reason,
        http_status=http_status,
    )


def _extract_page(
    page: SourcePage, claims: list[Claim], client: LLMClient, cache: EvidenceCache | None
) -> tuple[dict[str, ClaimEvidence], list[EvidenceIssue]]:
    base = {
        "source_type": page.source_type,
        "source_url": page.final_url,
        "fetched_at": page.fetched_at,
    }
    claim_ids = {claim.id for claim in claims}
    accepted: dict[str, list[str]] = {claim.id: [] for claim in claims}
    answered: set[str] = set()
    issues: list[EvidenceIssue] = []

    def issue(claim_id: str, reason: IssueReason, excerpt: str | None = None) -> None:
        issues.append(
            EvidenceIssue(
                place_name=page.place_name, claim_id=claim_id, excerpt=excerpt, reason=reason
            )
        )

    chunks = split_text(page.text)
    for index, chunk in enumerate(chunks, start=1):
        try:
            output = _call(claims, chunk, client, cache)
        except LLMError as exc:
            error = f"LLM call failed for chunk {index} of {len(chunks)}: {exc}"
            failed = {
                claim.id: ClaimEvidence(
                    claim_id=claim.id,
                    place_name=claim.place_name,
                    status="failed",
                    reason="llm_error",
                    error=error,
                    **base,
                )
                for claim in claims
            }
            return failed, issues

        for result in output.results:
            if result.claim_id not in claim_ids:
                issue(result.claim_id, "unknown_claim_id")
                continue
            answered.add(result.claim_id)
            for excerpt in result.excerpts:
                span = find_excerpt(chunk, excerpt)
                if span is None:
                    issue(result.claim_id, "excerpt_not_found", excerpt)
                elif span in accepted[result.claim_id]:
                    issue(result.claim_id, "duplicate", excerpt)
                elif len(accepted[result.claim_id]) >= MAX_EXCERPTS_PER_CLAIM:
                    issue(result.claim_id, "too_many_excerpts", excerpt)
                else:
                    accepted[result.claim_id].append(span)

    results = {}
    for claim in claims:
        if claim.id not in answered:
            results[claim.id] = ClaimEvidence(
                claim_id=claim.id,
                place_name=claim.place_name,
                status="failed",
                reason="missing_from_response",
                error="The LLM returned no result for this claim",
                **base,
            )
            continue
        evidence = [
            _to_evidence(claim.id, n, span, page)
            for n, span in enumerate(accepted[claim.id], start=1)
        ]
        results[claim.id] = ClaimEvidence(
            claim_id=claim.id,
            place_name=claim.place_name,
            status="found" if evidence else "none_found",
            evidence=evidence,
            **base,
        )
    return results, issues


def _call(
    claims: list[Claim], chunk: str, client: LLMClient, cache: EvidenceCache | None
) -> ExtractedEvidenceList:
    user_prompt = build_evidence_user_prompt(claims, chunk)
    if cache is not None and (cached := cache.get(user_prompt)) is not None:
        logger.info("Evidence cache hit")
        return cached
    response = client.complete_structured(
        system_prompt=EVIDENCE_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_model=ExtractedEvidenceList,
    )
    logger.info(
        "LLM call used %d input and %d output tokens",
        response.usage.input_tokens,
        response.usage.output_tokens,
    )
    if cache is not None:
        try:
            cache.put(user_prompt, response.output)
        except OSError as exc:
            logger.warning("Could not write evidence cache: %s", exc)
    return response.output


def _to_evidence(claim_id: str, number: int, excerpt: str, page: SourcePage) -> Evidence:
    assert page.final_url is not None and page.fetched_at is not None  # fetched page
    return Evidence(
        id=f"{claim_id}-ev-{number}",
        claim_id=claim_id,
        source_url=page.final_url,  # validated as an HttpUrl by Evidence
        source_title=page.title or page.place_name,
        content_excerpt=excerpt,
        retrieved_at=page.fetched_at,
    )


# --- Multi-page retrieval (Phase 1) ---------------------------------------------


def extract_evidence_retrieved(
    claims: list[Claim],
    pages: list[SourcePage],
    client: LLMClient,
    cache: EvidenceCache | None = None,
    *,
    settings: RetrievalSettings,
    retriever: Retriever | None = None,
) -> tuple[list[ClaimEvidence], list[EvidenceIssue]]:
    """One `ClaimEvidence` per claim (in claim order), from the top-k chunks of all of
    the claim's fetched pages; and the rejected LLM output.

    - No fetched page: `page_unavailable` with the first page's reason, as before.
    - No chunk matches the claim: `none_found` without an LLM call.
    - Otherwise one LLM call with the retrieved chunks, in page order, separated by a
      blank line. An excerpt is accepted only if it occurs within one retrieved chunk.

    `source_url` and `fetched_at` of the record describe the homepage; every evidence
    item carries the URL of the page it was copied from.
    """
    retriever = retriever or create_retriever(settings)
    chunks_by_page: dict[int, list[Chunk]] = {}
    results: list[ClaimEvidence] = []
    issues: list[EvidenceIssue] = []
    for claim in claims:
        claim_pages = [p for p in pages if claim.id in p.claim_ids]
        fetched = [p for p in claim_pages if p.status == "fetched" and p.text]
        if not fetched:
            first = claim_pages[0] if claim_pages else None
            results.append(
                _unavailable(claim, (first.reason if first else None) or "no_page", first)
            )
            continue
        for page in fetched:
            if id(page) not in chunks_by_page:
                assert page.final_url is not None
                chunks_by_page[id(page)] = chunk_page(
                    text=page.text,
                    source_url=page.final_url,
                    page_title=page.title,
                    place_name=page.place_name,
                    settings=settings.chunking,
                )
        record, claim_issues = _extract_retrieved(
            claim, fetched, chunks_by_page, client, cache, settings, retriever
        )
        results.append(record)
        issues += claim_issues
    return results, issues


def _extract_retrieved(
    claim: Claim,
    pages: list[SourcePage],
    chunks_by_page: dict[int, list[Chunk]],
    client: LLMClient,
    cache: EvidenceCache | None,
    settings: RetrievalSettings,
    retriever: Retriever,
) -> tuple[ClaimEvidence, list[EvidenceIssue]]:
    chunks = [chunk for page in pages for chunk in chunks_by_page[id(page)]]
    query = build_query(
        claim.normalized_statement,
        claim.claim_type,
        claim.scope,
        expansion=settings.query_expansion,
        expansion_weight=settings.expansion_weight,
    )
    hits = retriever.retrieve(query, chunks, settings.top_k)
    return extract_from_hits(claim, pages, chunks, query, hits, client, cache, settings)


def extract_from_hits(
    claim: Claim,
    pages: list[SourcePage],
    chunks: list[Chunk],
    query: Query,
    hits: Sequence[ScoredChunk],
    client: LLMClient,
    cache: EvidenceCache | None,
    settings: RetrievalSettings,
    agent: AgentTrace | None = None,
    bm25_ranks: dict[str, int] | None = None,
) -> tuple[ClaimEvidence, list[EvidenceIssue]]:
    """Evidence for one claim from chosen chunks of its fetched pages (homepage first).

    Used by fixed retrieval (the BM25 top-k) and by the agent (the chunks it
    submitted). No hits: `none_found` without an LLM call. Otherwise one call with the
    chunks in page order; an excerpt is accepted only within one of them.
    """
    home = pages[0]
    searched = [p.final_url for p in pages if p.final_url]

    def record(**fields: Any) -> ClaimEvidence:
        evidence_by_chunk = fields.pop("evidence_by_chunk", None)
        return ClaimEvidence(
            claim_id=claim.id,
            place_name=claim.place_name,
            source_type=home.source_type,
            source_url=home.final_url,
            fetched_at=home.fetched_at,
            retrieval=trace_of(
                settings, query, searched, len(chunks), hits, evidence_by_chunk, bm25_ranks
            ),
            agent=agent,
            **fields,
        )

    if not hits:
        return record(status="none_found"), []

    # Chunks in page order, so the model reads them as they appear on the site.
    position = {chunk.chunk_id: n for n, chunk in enumerate(chunks)}
    ordered = sorted((hit.chunk for hit in hits), key=lambda c: position[c.chunk_id])
    try:
        output = _call([claim], "\n\n".join(c.text for c in ordered), client, cache)
    except LLMError as exc:
        return record(status="failed", reason="llm_error", error=f"LLM call failed: {exc}"), []

    issues: list[EvidenceIssue] = []

    def issue(claim_id: str, reason: IssueReason, excerpt: str | None = None) -> None:
        issues.append(
            EvidenceIssue(
                place_name=claim.place_name, claim_id=claim_id, excerpt=excerpt, reason=reason
            )
        )

    accepted: list[tuple[str, Chunk]] = []
    answered = False
    for result in output.results:
        if result.claim_id != claim.id:
            issue(result.claim_id, "unknown_claim_id")
            continue
        answered = True
        for excerpt in result.excerpts:
            located = _locate(excerpt, ordered)
            if located is None:
                issue(claim.id, "excerpt_not_found", excerpt)
            elif any(
                span == located[0] and chunk.source_url == located[1].source_url
                for span, chunk in accepted
            ):
                issue(claim.id, "duplicate", excerpt)
            elif len(accepted) >= MAX_EXCERPTS_PER_CLAIM:
                issue(claim.id, "too_many_excerpts", excerpt)
            else:
                accepted.append(located)

    if not answered:
        return record(
            status="failed",
            reason="missing_from_response",
            error="The LLM returned no result for this claim",
        ), issues

    page_by_url = {page.final_url: page for page in reversed(pages)}
    evidence: list[Evidence] = []
    evidence_by_chunk: dict[str, list[str]] = {}
    for number, (span, chunk) in enumerate(accepted, start=1):
        item = _to_evidence(claim.id, number, span, page_by_url[chunk.source_url])
        evidence.append(item)
        evidence_by_chunk.setdefault(chunk.chunk_id, []).append(item.id)
    return record(
        status="found" if evidence else "none_found",
        evidence=evidence,
        evidence_by_chunk=evidence_by_chunk,
    ), issues


def _locate(excerpt: str, chunks: list[Chunk]) -> tuple[str, Chunk] | None:
    """The exact span of the excerpt in the first chunk that contains it."""
    for chunk in chunks:
        if (span := find_excerpt(chunk.text, excerpt)) is not None:
            return span, chunk
    return None
