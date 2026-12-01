"""User-facing results of a completed run, with anchors into the original guide (M6.1).

Built from the saved `VerificationFile` only: verdicts and explanations are shown as
M4 saved them, labels and reasons come from the report module, and URLs pass
`safe_url`. Raw errors, rejected LLM output, and page text are left out.

Anchors: a claim's `original_excerpt` is an exact span of the guide (extraction stores
the matching source span), so it is located with a plain substring search. Only the
first occurrence is anchored, as extraction also matched the first one;
`occurrences` tells how often the excerpt appears. Excerpts may span lines.
"""

from datetime import datetime

from roamly.report import display_label, safe_url, summarize, user_reason_text
from roamly.verification_cli import VerificationFile
from roamly.web.schemas import (
    AnchorView,
    ClaimResultView,
    EvidenceView,
    ResultsResponse,
    SegmentView,
    SummaryView,
)


def summary_view(result: VerificationFile) -> SummaryView:
    summary = summarize(result)
    return SummaryView(
        total=summary.total,
        supported=summary.supported,
        contradicted=summary.contradicted,
        unable_to_verify=summary.unable_to_verify,
        not_verified=summary.not_verified,
        verification_failed=summary.failed,
        completed_checks=summary.completed,
    )


def find_anchor(guide_text: str, excerpt: str) -> AnchorView | None:
    """The first occurrence of `excerpt`, and how many (possibly overlapping) there are."""
    if not excerpt:
        return None
    start = guide_text.find(excerpt)
    if start < 0:
        return None
    occurrences, position = 0, start
    while position >= 0:
        occurrences += 1
        position = guide_text.find(excerpt, position + 1)
    return AnchorView(start=start, end=start + len(excerpt), occurrences=occurrences)


def build_segments(guide_text: str, anchors: list[tuple[str, AnchorView]]) -> list[SegmentView]:
    """Split the guide at every anchor boundary into consecutive pieces.

    Each piece lists the claims whose anchors cover it (in claim order), so a piece
    covered by overlapping excerpts belongs to all of those claims. Neighbouring
    pieces with the same claims are merged. The pieces cover the whole text.
    """
    cuts = sorted(
        {0, len(guide_text), *(a.start for _, a in anchors), *(a.end for _, a in anchors)}
    )
    segments: list[SegmentView] = []
    for start, end in zip(cuts, cuts[1:], strict=False):
        claim_ids = [cid for cid, a in anchors if a.start <= start and end <= a.end]
        if segments and segments[-1].claim_ids == claim_ids:
            last = segments[-1]
            segments[-1] = SegmentView(
                start=last.start, end=end, text=guide_text[last.start : end], claim_ids=claim_ids
            )
        else:
            segments.append(
                SegmentView(start=start, end=end, text=guide_text[start:end], claim_ids=claim_ids)
            )
    return segments


def build_results(run_id: str, guide_text: str, result: VerificationFile) -> ResultsResponse:
    claims = {c.id: c for c in result.evidence.pages.places.extraction.claims}
    records = {r.claim_id: r for r in result.evidence.claims}
    views: list[ClaimResultView] = []
    anchors: list[tuple[str, AnchorView]] = []
    for verification in result.claims:
        claim = claims[verification.claim_id]
        record = records[verification.claim_id]
        cited = set(verification.evidence_ids)
        # Cited evidence first (in the order the verdict cites it), then the rest.
        order = {evidence_id: n for n, evidence_id in enumerate(verification.evidence_ids)}
        evidence = sorted(record.evidence, key=lambda e: (e.id not in cited, order.get(e.id, 0)))
        anchor = find_anchor(guide_text, claim.original_excerpt)
        if anchor is not None:
            anchors.append((claim.id, anchor))
        views.append(
            ClaimResultView(
                claim_id=claim.id,
                place_name=claim.place_name,
                claim_type=claim.claim_type,
                original_excerpt=claim.original_excerpt,
                normalized_statement=claim.normalized_statement,
                scope=claim.scope,
                label=display_label(verification),
                status=verification.status,
                verdict=verification.verdict,
                explanation=(verification.explanation if verification.reason is None else None),
                reason_text=user_reason_text(verification, record),
                evidence=[
                    EvidenceView(
                        evidence_id=item.id,
                        excerpt=item.content_excerpt,
                        source_url=safe_url(str(item.source_url)),
                        retrieved_at=item.retrieved_at,
                        cited=item.id in cited,
                    )
                    for item in evidence
                ],
                checked_url=safe_url(record.source_url),
                retrieved_at=record.fetched_at,
                anchor=anchor,
            )
        )
    times: list[datetime] = sorted(r.fetched_at for r in records.values() if r.fetched_at)
    return ResultsResponse(
        run_id=run_id,
        destination=result.evidence.pages.places.destination or "",
        guide_text=guide_text,
        summary=summary_view(result),
        retrieved_from=times[0] if times else None,
        retrieved_to=times[-1] if times else None,
        claims=views,
        segments=build_segments(guide_text, anchors),
    )
