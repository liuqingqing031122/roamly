"""Multi-page evidence extraction: retrieval, provenance, validation, fallbacks."""

from datetime import UTC, datetime
from typing import Any

import pytest
from rag_support import HOME, HOURS_URL, TICKETS_URL, Site, claim, make_fetcher, resolution

from roamly.evidence import (
    MAX_EXCERPTS_PER_CLAIM,
    ExtractedEvidence,
    ExtractedEvidenceList,
    extract_evidence,
    extract_evidence_retrieved,
)
from roamly.llm import FakeLLMClient, LLMAPIError
from roamly.retrieval import RetrievalSettings
from roamly.site_crawl import CrawlSettings, fetch_official_sites
from roamly.verification import LLMVerification, verify_claims
from roamly.web_fetch import SourcePage

SETTINGS = RetrievalSettings(top_k=3)
HOURS = claim("Torre Exemplo is open every day from 9am to 7pm.", scope=["every day"])
GROUPS = claim("Groups must reserve in advance.", claim_type="reservation", claim_id="claim-2")


def site_pages(**crawl: Any) -> list[SourcePage]:
    pages, _ = fetch_official_sites(
        [resolution(claim_ids=["claim-1", "claim-2"])],
        make_fetcher(Site()),
        CrawlSettings(max_depth=2, **crawl),
    )
    return pages


def output(*results: tuple[str, list[str]]) -> ExtractedEvidenceList:
    return ExtractedEvidenceList(
        results=[ExtractedEvidence(claim_id=c, excerpts=e) for c, e in results]
    )


def run(claims: list, pages: list[SourcePage], *outputs: Any, **kwargs: Any):  # type: ignore[no-untyped-def]
    client = FakeLLMClient(outputs=list(outputs))
    records, issues = extract_evidence_retrieved(
        claims, pages, client, settings=kwargs.pop("settings", SETTINGS), **kwargs
    )
    return records, issues, client


def test_evidence_from_a_linked_page_cites_that_page() -> None:
    pages = site_pages()
    [record], issues, client = run(
        [HOURS], pages, output(("claim-1", ["Todos os dias\n09h00 às 19h00"]))
    )

    assert record.status == "found" and issues == []
    [evidence] = record.evidence
    assert str(evidence.source_url) == HOURS_URL  # the page with the passage
    assert evidence.source_title == "Horários | Torre Exemplo"
    assert evidence.content_excerpt == "Todos os dias\n09h00 às 19h00"
    hours_page = next(p for p in pages if p.final_url == HOURS_URL)
    assert evidence.content_excerpt in hours_page.text
    # The record names the homepage; the trace lists every page searched.
    assert record.source_url == HOME
    assert record.retrieval is not None
    assert record.retrieval.pages_searched[0] == HOME
    assert HOURS_URL in record.retrieval.pages_searched
    [cited_hit] = [h for h in record.retrieval.hits if h.evidence_ids]
    assert (cited_hit.source_url, cited_hit.evidence_ids) == (HOURS_URL, ["claim-1-ev-1"])
    assert len(client.calls) == 1


def test_prompt_holds_only_the_retrieved_chunks_with_the_unchanged_system_prompt() -> None:
    from roamly.evidence_prompt import EVIDENCE_SYSTEM_PROMPT

    pages = site_pages()
    top_1 = RetrievalSettings(top_k=1)
    _, _, client = run([HOURS], pages, output(("claim-1", [])), settings=top_1)

    [call] = client.calls
    assert call.system_prompt == EVIDENCE_SYSTEM_PROMPT
    assert "09h00 às 19h00" in call.user_prompt
    assert "Suba os 240 degraus" not in call.user_prompt  # homepage chunk not retrieved
    assert '"claim_id": "claim-1"' in call.user_prompt
    assert "claim-2" not in call.user_prompt  # one claim per call


def test_each_claim_gets_its_own_retrieval_and_call() -> None:
    pages = site_pages()
    records, _, client = run(
        [HOURS, GROUPS],
        pages,
        output(("claim-1", ["Todos os dias\n09h00 às 19h00"])),
        output(("claim-2", ["Grupos com mais de 10 pessoas devem reservar com antecedência."])),
    )

    assert [r.status for r in records] == ["found", "found"]
    assert str(records[1].evidence[0].source_url) == (
        "https://www.torre.example/pt/bilhetes/grupos"
    )
    assert "devem reservar" in client.calls[1].user_prompt
    assert records[0].retrieval and records[1].retrieval
    assert records[0].retrieval.hits != records[1].retrieval.hits


def test_excerpt_outside_the_retrieved_chunks_is_rejected() -> None:
    pages = site_pages()
    # On the homepage, but not in the one chunk retrieved for this claim.
    [record], issues, _ = run(
        [HOURS],
        pages,
        output(("claim-1", ["Suba os 240 degraus e veja a cidade do alto."])),
        settings=RetrievalSettings(top_k=1),
    )

    assert record.status == "none_found"
    assert [(i.reason, i.excerpt) for i in issues] == [
        ("excerpt_not_found", "Suba os 240 degraus e veja a cidade do alto.")
    ]


def test_excerpt_spanning_two_chunks_is_rejected() -> None:
    pages = site_pages()
    [record], issues, client = run([HOURS], pages, output(("claim-1", [])))
    # Two consecutive chunks of the prompt, joined across the separator.
    text = client.calls[0].user_prompt.split("<website_text>\n")[1].split("\n</website_text>")[0]
    first, second = text.split("\n\n")[:2]
    across = f"{first.splitlines()[-1]} {second.splitlines()[0]}"

    [record], issues, _ = run([HOURS], pages, output(("claim-1", [across])))

    assert record.status == "none_found"
    assert issues[0].reason == "excerpt_not_found"


def test_no_matching_chunk_means_none_found_without_an_llm_call() -> None:
    page = next(p for p in site_pages() if p.final_url == HOME)
    wheelchair = claim("Wheelchair users can take the lift.", claim_type="reservation")
    settings = RetrievalSettings(query_expansion=False)

    [record], issues, client = run([wheelchair], [page], settings=settings)

    assert (record.status, record.reason, issues, client.calls) == ("none_found", None, [], [])
    assert record.retrieval is not None and record.retrieval.hits == []
    assert record.retrieval.chunks_indexed >= 1


def test_unavailable_pages_keep_their_reason() -> None:
    skipped = SourcePage(
        status="skipped", reason="robots_disallowed", place_name="Torre Exemplo",
        place_id=None, claim_ids=["claim-1"], website=HOME,
    )  # fmt: skip
    records, _, client = run([HOURS, GROUPS], [skipped])

    assert [(r.status, r.reason) for r in records] == [
        ("page_unavailable", "robots_disallowed"),
        ("page_unavailable", "no_page"),  # claim-2 is on no page
    ]
    assert client.calls == []


def test_llm_failure_affects_only_that_claim() -> None:
    pages = site_pages()

    class FailsFirst(FakeLLMClient):
        def complete_structured(self, **kwargs: Any) -> Any:  # type: ignore[override]
            if not self.calls:
                self.calls.append(None)  # type: ignore[arg-type]
                raise LLMAPIError("down", status_code=503)
            return super().complete_structured(**kwargs)

    client = FailsFirst(outputs=[output(("claim-2", []))] * 2)
    records, _ = extract_evidence_retrieved([HOURS, GROUPS], pages, client, settings=SETTINGS)

    assert [(r.status, r.reason) for r in records] == [
        ("failed", "llm_error"),
        ("none_found", None),
    ]
    assert records[0].retrieval is not None and records[0].retrieval.hits  # still recorded


def test_missing_and_unknown_claim_ids() -> None:
    pages = site_pages()
    [record], issues, _ = run([HOURS], pages, output(("claim-9", ["Todos os dias"])))

    assert (record.status, record.reason) == ("failed", "missing_from_response")
    assert [i.reason for i in issues] == ["unknown_claim_id"]


def test_duplicates_and_too_many_excerpts() -> None:
    pages = site_pages()
    excerpts = [
        "Todos os dias",
        "Todos os dias",
        "09h00 às 19h00",
        "Horário",
        "Última entrada às 18h30",
        "Encerramento",
        "Encerrado a 25 de dezembro",
    ]
    [record], issues, _ = run([HOURS], pages, output(("claim-1", excerpts)))

    assert len(record.evidence) == MAX_EXCERPTS_PER_CLAIM
    assert [i.reason for i in issues] == ["duplicate", "too_many_excerpts"]
    assert [e.id for e in record.evidence] == [f"claim-1-ev-{n}" for n in range(1, 6)]


def test_verdict_citations_point_to_the_linked_page() -> None:
    pages = site_pages()
    records, _, _ = run([HOURS], pages, output(("claim-1", ["Todos os dias\n09h00 às 19h00"])))
    client = FakeLLMClient(
        outputs=[
            LLMVerification(
                claim_id="claim-1",
                verdict="supported",
                explanation="Open every day from 09h00 to 19h00.",
                evidence_ids=["claim-1-ev-1"],
            )
        ]
    )

    [verification] = verify_claims([HOURS], records, client)

    assert verification.verdict == "supported"
    assert verification.source_urls == [HOURS_URL]


def test_single_page_extraction_still_reads_only_the_homepage() -> None:
    """The baseline is unchanged even when linked pages are present."""
    pages = site_pages()
    client = FakeLLMClient(outputs=[output(("claim-1", []), ("claim-2", []))])

    records, _ = extract_evidence([HOURS, GROUPS], pages, client)

    [call] = client.calls
    assert "Bem-vindo à Torre Exemplo" in call.user_prompt
    assert "09h00 às 19h00" not in call.user_prompt
    assert [r.source_url for r in records] == [HOME, HOME]
    assert all(r.retrieval is None for r in records)


@pytest.mark.parametrize("top_k", [1, 2])
def test_top_k_limits_the_context(top_k: int) -> None:
    pages = site_pages()
    [record], _, client = run(
        [HOURS], pages, output(("claim-1", [])), settings=RetrievalSettings(top_k=top_k)
    )

    assert record.retrieval is not None and len(record.retrieval.hits) == top_k
    assert client.calls[0].user_prompt.count("\n\n") >= top_k - 1


def test_fetched_at_and_titles_come_from_the_cited_page() -> None:
    pages = site_pages()
    later = datetime(2026, 12, 9, tzinfo=UTC)
    pages = [
        p.model_copy(update={"fetched_at": later}) if p.final_url == TICKETS_URL else p
        for p in pages
    ]
    [record], _, _ = run(
        [GROUPS.model_copy(update={"id": "claim-1"})],
        pages,
        output(("claim-1", ["Os bilhetes podem ser comprados online ou na bilheteira."])),
    )

    [evidence] = record.evidence
    assert (str(evidence.source_url), evidence.retrieved_at) == (TICKETS_URL, later)
    assert record.fetched_at != later  # the record's time is the homepage's


def test_http_failures_keep_their_status() -> None:
    refused = SourcePage(
        status="failed", reason="http_error", error="HTTP 403", http_status=403,
        requested_url=HOME, final_url=HOME, place_name="Torre Exemplo", place_id=None,
        claim_ids=["claim-1"], website=HOME,
    )  # fmt: skip
    records, _, client = run([HOURS, GROUPS], [refused])

    assert [(r.status, r.reason, r.http_status) for r in records] == [
        ("page_unavailable", "http_error", 403),
        ("page_unavailable", "no_page", None),
    ]
    assert client.calls == []
