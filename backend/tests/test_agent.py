"""The evidence agent: tool-calling loop, limits, safety, provenance, fallback (offline)."""

import json
from collections.abc import Callable
from typing import Any

from rag_support import (
    HOME,
    HOME_HTML,
    HOURS_HTML,
    HOURS_URL,
    Site,
    claim,
    default_routes,
    html,
    make_fetcher,
    resolution,
    ticking_clock,
)

from roamly.agent import TOOLS, AgentRunResult, extract_evidence_agent
from roamly.agent_models import AgentSettings
from roamly.chunking import chunk_page
from roamly.domain import Claim
from roamly.evidence import ExtractedEvidence, ExtractedEvidenceList, extract_evidence_retrieved
from roamly.llm import FakeLLMClient, LLMAPIError, TokenUsage, ToolCall, ToolTurn
from roamly.retrieval import RetrievalSettings
from roamly.site_crawl import CrawlSettings, SiteLink, fetch_official_sites
from roamly.web_fetch import SourcePage, extract_text

NOTICES_URL = "https://www.torre.example/pt/avisos"
NOTICES_HTML = """<html><head><title>Avisos | Torre Exemplo</title></head><body>
<h2>Avisos</h2>
<p>Encerrado às segundas-feiras em janeiro, para manutenção.</p>
</body></html>"""
NOTICE = "Encerrado às segundas-feiras em janeiro, para manutenção."
CLOSURE = claim(
    "Torre Exemplo is closed on Mondays in January.",
    claim_type="closure",
    scope=["on Mondays", "in January"],
)
HOURS = claim("Torre Exemplo is open every day from 9am to 7pm.", claim_id="claim-2")
RETRIEVAL = RetrievalSettings()
CRAWL = CrawlSettings()


def routes() -> dict[str, Any]:
    """The offline site, with a notices page that no visitor-information word links to."""
    result = default_routes()
    result[HOME] = html(HOME_HTML.replace("</nav>", '<a href="/pt/avisos">Avisos</a>\n</nav>'))
    result[NOTICES_URL] = html(NOTICES_HTML)
    return result


def chunk_ids(url: str, page_html: str) -> list[str]:
    title, text = extract_text(page_html)
    chunks = chunk_page(
        text=text, source_url=url, page_title=title, place_name="Torre Exemplo",
        settings=RETRIEVAL.chunking,
    )  # fmt: skip
    return [c.chunk_id for c in chunks]


NOTICE_CHUNK = chunk_ids(NOTICES_URL, NOTICES_HTML)[0]
HOURS_CHUNK = chunk_ids(HOURS_URL, HOURS_HTML)[0]


def tool(name: str, args: dict[str, Any] | str, call_id: str = "") -> ToolCall:
    arguments = args if isinstance(args, str) else json.dumps(args)
    return ToolCall(id=call_id or f"call-{name}", name=name, arguments=arguments)


def turn(*calls: ToolCall, tokens: int = 100, content: str | None = None) -> ToolTurn:
    return ToolTurn(content=content, tool_calls=list(calls), usage=TokenUsage(tokens, tokens // 10))


def submit(*ids: str, assessment: str = "sufficient") -> ToolTurn:
    return turn(tool("submit_evidence", {"chunk_ids": list(ids), "assessment": assessment}))


def evidence(claim_id: str, *excerpts: str) -> ExtractedEvidenceList:
    return ExtractedEvidenceList(
        results=[ExtractedEvidence(claim_id=claim_id, excerpts=list(excerpts))]
    )


def step4(site: Site, claim_ids: list[str]) -> tuple[list[SourcePage], list[SiteLink]]:
    links: list[SiteLink] = []
    pages, _ = fetch_official_sites(
        [resolution(claim_ids=claim_ids)], make_fetcher(site), CRAWL, links_out=links
    )
    return pages, links


def run(
    client: FakeLLMClient,
    claims: list[Claim] | None = None,
    *,
    settings: AgentSettings | None = None,
    site: Site | None = None,
    clock: Callable[[], float] | None = None,
    pages: list[SourcePage] | None = None,
) -> tuple[AgentRunResult, Site]:
    claims = claims or [CLOSURE]
    site = site or Site(routes())
    found, links = step4(site, [c.id for c in claims])
    kwargs = {"clock": clock} if clock else {}
    result = extract_evidence_agent(
        claims,
        pages if pages is not None else found,
        links,
        client,
        make_fetcher(site),
        retrieval=RETRIEVAL,
        agent=settings or AgentSettings(),
        crawl=CRAWL,
        **kwargs,
    )
    return result, site


def tool_messages(client: FakeLLMClient, request: int) -> list[dict[str, Any]]:
    messages, _ = client.tool_requests[request]
    return [json.loads(m["content"]) for m in messages if m["role"] == "tool"]


MULTI_STEP = [
    turn(tool("search_official_pages", {"query": "avisos encerramento"})),
    turn(tool("fetch_page", {"url": NOTICES_URL})),
    turn(tool("retrieve_evidence", {"query": "encerrado segundas-feiras janeiro"})),
    submit(NOTICE_CHUNK),
]


# --- Tool selection ------------------------------------------------------------------


def test_multi_step_search_fetch_retrieve_submit() -> None:
    client = FakeLLMClient(outputs=[evidence("claim-1", NOTICE)], turns=list(MULTI_STEP))

    result, site = run(client)

    [record] = result.claims
    assert record.status == "found"
    [item] = record.evidence
    assert (str(item.source_url), item.content_excerpt) == (NOTICES_URL, NOTICE)
    trace = record.agent
    assert trace is not None
    assert (trace.outcome, trace.stop_reason, trace.iterations) == ("agent", "submitted", 4)
    assert [c.name for c in trace.tool_calls] == [
        "search_official_pages",
        "fetch_page",
        "retrieve_evidence",
        "submit_evidence",
    ]
    assert all(c.status == "ok" for c in trace.tool_calls)
    assert trace.pages_fetched == [NOTICES_URL]
    assert trace.selected_chunk_ids == [NOTICE_CHUNK]
    assert [p.final_url for p in result.pages] == [NOTICES_URL]
    assert result.pages[0].page_role == "linked" and result.pages[0].found_on == HOME
    # The page was fetched once, by the agent, through the safe fetcher.
    assert site.pages.count(NOTICES_URL) == 1
    # Each tool result went back to the model under its call id.
    searched, fetched, retrieved = tool_messages(client, 3)
    assert searched["links"][0]["url"] == NOTICES_URL
    assert fetched["status"] == "fetched" and fetched["passages"] == 1
    assert retrieved["passages"][0]["chunk_id"] == NOTICE_CHUNK
    last_messages, tool_names = client.tool_requests[3]
    assert tool_names == [t.name for t in TOOLS]
    assert [m["role"] for m in last_messages] == [
        "system", "user", "assistant", "tool", "assistant", "tool", "assistant", "tool",
    ]  # fmt: skip
    assert last_messages[3]["tool_call_id"] == "call-search_official_pages"
    # Token usage is recorded; the evidence prompt is the unchanged one.
    assert (trace.input_tokens, trace.output_tokens) == (400, 40)
    assert NOTICE in client.calls[0].user_prompt


def test_fixed_rag_takes_another_path_on_the_same_site() -> None:
    """Deterministic comparison: fixed multi-page RAG never reads the notices page."""
    site = Site(routes())
    pages, _ = step4(site, ["claim-1"])
    rag_client = FakeLLMClient(outputs=[evidence("claim-1")])

    [rag], _ = extract_evidence_retrieved([CLOSURE], pages, rag_client, settings=RETRIEVAL)

    assert NOTICES_URL not in site.pages
    assert rag.retrieval is not None
    assert NOTICES_URL not in rag.retrieval.pages_searched
    assert rag.retrieval.hits[0].source_url == HOURS_URL  # "Encerrado a 25 de dezembro"
    assert NOTICE not in rag_client.calls[0].user_prompt

    agent_client = FakeLLMClient(outputs=[evidence("claim-1", NOTICE)], turns=list(MULTI_STEP))
    [agent] = run(agent_client)[0].claims
    assert agent.retrieval is not None and NOTICES_URL in agent.retrieval.pages_searched


def test_early_stop_when_the_first_passages_suffice() -> None:
    client = FakeLLMClient(
        outputs=[evidence("claim-2", "Todos os dias\n09h00 às 19h00")],
        turns=[submit(HOURS_CHUNK)],
    )

    result, site = run(client, [HOURS])

    [record] = result.claims
    assert record.status == "found" and str(record.evidence[0].source_url) == HOURS_URL
    assert record.agent is not None and record.agent.iterations == 1
    assert len(client.tool_requests) == 1 and result.pages == []
    # The first message already held the retrieved passage and its id.
    [_, user] = client.tool_requests[0][0]
    assert HOURS_CHUNK in user["content"] and "09h00 às 19h00" in user["content"]
    assert NOTICES_URL not in site.pages


def test_insufficient_submission_finds_nothing_without_an_evidence_call() -> None:
    client = FakeLLMClient(outputs=[], turns=[submit(assessment="insufficient")])

    [record] = run(client)[0].claims

    assert (record.status, record.reason) == ("none_found", None)
    assert record.agent is not None and record.agent.assessment == "insufficient"
    assert client.calls == []


# --- Invalid and redundant calls ---------------------------------------------------


def test_invalid_calls_are_reported_to_the_model_and_recovered_from() -> None:
    client = FakeLLMClient(
        outputs=[evidence("claim-2", "Todos os dias")],
        turns=[
            turn(
                tool("browse_web", {"url": "https://example.org"}, "c1"),
                tool("retrieve_evidence", "{not json", "c2"),
                tool("retrieve_evidence", {"query": "x", "place": "Other"}, "c3"),
            ),
            submit(HOURS_CHUNK),
        ],
    )

    [record] = run(client, [HOURS], settings=AgentSettings(max_invalid_calls=4))[0].claims

    assert record.status == "found" and record.agent is not None
    first, second, third, _ = record.agent.tool_calls
    assert (first.status, first.error) == ("error", "unknown tool 'browse_web'")
    assert second.error == "arguments are not valid JSON" and second.arguments == "{not json"
    assert third.error == "invalid arguments: place"
    errors = [r["error"] for r in tool_messages(client, 1)]
    assert len(errors) == 3


def test_too_many_invalid_calls_fall_back() -> None:
    bad = tool("fetch_page", {"href": HOURS_URL})
    client = FakeLLMClient(outputs=[evidence("claim-1")], turns=[turn(bad, bad, bad, bad)])

    [record] = run(client, settings=AgentSettings(max_invalid_calls=3))[0].claims

    assert record.agent is not None
    assert (record.agent.outcome, record.agent.stop_reason) == ("fallback", "invalid_calls")
    assert len(record.agent.tool_calls) == 3


def test_repeated_calls_reuse_results_and_never_fetch_twice() -> None:
    search = tool("search_official_pages", {"query": "avisos"})
    fetch = tool("fetch_page", {"url": NOTICES_URL})
    client = FakeLLMClient(
        outputs=[evidence("claim-1")],
        turns=[turn(search, search), turn(fetch), turn(fetch), submit(assessment="insufficient")],
    )

    result, site = run(client)

    [record] = result.claims
    assert record.agent is not None
    statuses = [(c.name, c.status) for c in record.agent.tool_calls]
    assert statuses[:4] == [
        ("search_official_pages", "ok"),
        ("search_official_pages", "duplicate"),
        ("fetch_page", "ok"),
        ("fetch_page", "ok"),
    ]
    assert json.loads(record.agent.tool_calls[3].result)["status"] == "already_fetched"
    assert site.pages.count(NOTICES_URL) == 1


# --- Limits ------------------------------------------------------------------------


def _endless() -> list[ToolTurn]:
    return [turn(tool("retrieve_evidence", {"query": f"words {n}"}, f"c{n}")) for n in range(1, 30)]


def test_iteration_limit() -> None:
    client = FakeLLMClient(outputs=[evidence("claim-1")], turns=_endless())

    [record] = run(client, settings=AgentSettings(max_iterations=2))[0].claims

    assert record.agent is not None
    assert (record.agent.stop_reason, record.agent.iterations) == ("iteration_limit", 2)
    assert len(client.tool_requests) == 2


def test_tool_call_limit() -> None:
    calls = [tool("retrieve_evidence", {"query": f"q{n}"}, f"c{n}") for n in range(5)]
    client = FakeLLMClient(outputs=[evidence("claim-1")], turns=[turn(*calls)])

    [record] = run(client, settings=AgentSettings(max_tool_calls=3))[0].claims

    assert record.agent is not None
    assert (record.agent.stop_reason, len(record.agent.tool_calls)) == ("tool_call_limit", 3)


def test_time_budget() -> None:
    client = FakeLLMClient(outputs=[evidence("claim-1")], turns=_endless())

    [record] = run(
        client, settings=AgentSettings(claim_time_budget_seconds=5), clock=ticking_clock(2.0)
    )[0].claims

    assert record.agent is not None and record.agent.stop_reason == "time_budget"
    assert record.agent.outcome == "fallback"


def test_token_budget_per_claim_and_cost_estimate() -> None:
    expensive = [turn(tool("retrieve_evidence", {"query": f"q{n}"}), tokens=5_000) for n in "ab"]
    settings = AgentSettings(
        max_tokens_per_claim=5_000, input_price_per_mtok=1.0, output_price_per_mtok=2.0
    )
    client = FakeLLMClient(outputs=[evidence("claim-1")], turns=expensive)

    [record] = run(client, settings=settings)[0].claims

    assert record.agent is not None and record.agent.stop_reason == "token_budget"
    assert len(client.tool_requests) == 1
    assert record.agent.estimated_cost_usd == round(5_000 / 1e6 + 500 * 2 / 1e6, 6)


def test_run_token_budget_stops_later_claims_before_any_call() -> None:
    client = FakeLLMClient(
        outputs=[evidence("claim-1"), evidence("claim-2")],
        turns=[submit(assessment="insufficient")],
    )
    # The first turn uses 1,100 tokens; the run budget is 1,000.
    client.turns[0] = submit(assessment="insufficient")
    client.turns[0] = ToolTurn(None, client.turns[0].tool_calls, TokenUsage(1_000, 100))

    result, _ = run(client, [CLOSURE, HOURS], settings=AgentSettings(max_run_tokens=1_000))

    first, second = result.claims
    assert first.agent is not None and first.agent.outcome == "agent"
    assert second.agent is not None
    assert (second.agent.stop_reason, second.agent.iterations) == ("run_token_budget", 0)
    assert len(client.tool_requests) == 1
    assert (result.input_tokens, result.output_tokens) == (1_000, 100)


# --- Safety and the confirmed place --------------------------------------------------


def test_unsafe_and_unknown_urls_are_never_requested() -> None:
    urls = [
        "http://10.0.0.1/horarios",  # private address, linked from the homepage
        "https://tickets.other.example/comprar",  # another site, linked from the homepage
        "https://www.torre.example/pt/secret",  # same site, but not a known link
        "file:///etc/passwd",
    ]
    client = FakeLLMClient(
        outputs=[evidence("claim-1")],
        turns=[
            turn(*[tool("fetch_page", {"url": u}, f"c{n}") for n, u in enumerate(urls)]),
            submit(assessment="insufficient"),
        ],
    )

    result, site = run(client, settings=AgentSettings(max_invalid_calls=10))
    [record] = result.claims

    assert record.agent is not None
    *fetches, _ = record.agent.tool_calls
    assert all(c.error and c.error.startswith("unknown_url") for c in fetches)
    for url in urls:
        assert url not in site.requests


def test_redirect_off_site_and_robots_are_enforced_by_the_fetcher() -> None:
    client = FakeLLMClient(
        outputs=[evidence("claim-1")],
        turns=[
            turn(tool("fetch_page", {"url": "https://www.torre.example/pt/horario-antigo"})),
            turn(tool("fetch_page", {"url": "https://www.torre.example/pt/visitar"})),
            submit(assessment="insufficient"),
        ],
    )
    site = Site(routes())
    pages, links = step4(site, ["claim-1"])
    result = extract_evidence_agent(
        [CLOSURE], pages, links, client, make_fetcher(site),
        retrieval=RETRIEVAL, agent=AgentSettings(), crawl=CRAWL,
    )  # fmt: skip

    trace = result.claims[0].agent
    assert trace is not None
    first, second, _ = (json.loads(c.result) for c in trace.tool_calls)
    # The redirect target is on another site: refused before it is requested.
    assert (first["status"], first["reason"]) == ("skipped", "out_of_scope")
    assert (second["status"], second["reason"]) == ("skipped", "robots_disallowed")
    assert "https://elsewhere.example/" not in site.requests
    assert result.pages == []


def test_page_limit_per_place() -> None:
    client = FakeLLMClient(
        outputs=[evidence("claim-1")],
        turns=[
            turn(tool("fetch_page", {"url": NOTICES_URL})),
            submit(assessment="insufficient"),
        ],
    )

    result, site = run(client, settings=AgentSettings(max_pages_per_place=0))
    [record] = result.claims

    assert record.agent is not None
    assert record.agent.tool_calls[0].error is not None
    assert record.agent.tool_calls[0].error.startswith("page_limit")
    assert NOTICES_URL not in site.requests


def test_unconfirmed_place_is_never_given_to_the_agent() -> None:
    site = Site(routes())
    links: list[SiteLink] = []
    pages, _ = fetch_official_sites(
        [resolution(status="ambiguous", reason="multiple_matches", place=None)],
        make_fetcher(site),
        CRAWL,
        links_out=links,
    )
    client = FakeLLMClient(outputs=[], turns=[])

    result = extract_evidence_agent(
        [CLOSURE], pages, links, client, make_fetcher(site),
        retrieval=RETRIEVAL, agent=AgentSettings(), crawl=CRAWL,
    )  # fmt: skip

    [record] = result.claims
    assert (record.status, record.reason, record.agent) == (
        "page_unavailable",
        "place_not_resolved",
        None,
    )
    assert client.tool_requests == [] and site.requests == [] and links == []


def test_tools_cannot_name_a_place_or_a_website() -> None:
    for spec in TOOLS:
        properties = spec.parameters["properties"]
        assert spec.parameters["additionalProperties"] is False
        assert not {"place", "place_name", "website", "domain"} & set(properties)


# --- Provenance ----------------------------------------------------------------------


def test_unknown_chunk_ids_cannot_be_submitted() -> None:
    client = FakeLLMClient(
        outputs=[evidence("claim-1", NOTICE)],
        turns=[submit("ck-invented"), submit(NOTICE_CHUNK), turn(content="Done.")],
    )

    [record] = run(client)[0].claims

    # The notices chunk was never retrieved: both submissions are refused.
    assert record.agent is not None
    assert (record.agent.outcome, record.agent.stop_reason) == ("fallback", "no_submit")
    assert record.status == "none_found"
    assert all("unknown chunk ids" in (c.error or "") for c in record.agent.tool_calls)


def test_excerpts_must_come_from_the_submitted_chunks() -> None:
    turns = MULTI_STEP[:3] + [submit(NOTICE_CHUNK)]
    client = FakeLLMClient(
        outputs=[evidence("claim-1", "Encerrado a 25 de dezembro", NOTICE)], turns=turns
    )

    result, _ = run(client)

    [record] = result.claims
    assert [e.content_excerpt for e in record.evidence] == [NOTICE]
    assert [(i.reason, i.excerpt) for i in result.issues] == [
        ("excerpt_not_found", "Encerrado a 25 de dezembro")
    ]
    assert record.retrieval is not None
    [hit] = record.retrieval.hits
    assert (hit.source_url, hit.evidence_ids) == (NOTICES_URL, ["claim-1-ev-1"])


def test_pages_fetched_for_one_claim_serve_the_next_claim_of_the_place() -> None:
    later = claim("Torre Exemplo closes for maintenance in January.", "closure", "claim-2")
    client = FakeLLMClient(
        outputs=[evidence("claim-1", NOTICE), evidence("claim-2", NOTICE)],
        turns=[*MULTI_STEP, submit(NOTICE_CHUNK)],
    )

    result, site = run(client, [CLOSURE, later])

    assert [r.status for r in result.claims] == ["found", "found"]
    second = result.claims[1].agent
    assert second is not None and second.pages_fetched == [] and second.iterations == 1
    assert len(result.pages) == 1 and site.pages.count(NOTICES_URL) == 1


# --- Failure and fallback --------------------------------------------------------------


def test_llm_failure_falls_back_to_the_fixed_multi_page_result() -> None:
    client = FakeLLMClient(
        outputs=[evidence("claim-2", "Todos os dias")],
        turns=[LLMAPIError("down", status_code=503)],
    )

    [record] = run(client, [HOURS])[0].claims

    site = Site(routes())
    pages, _ = step4(site, ["claim-2"])
    [fixed], _ = extract_evidence_retrieved(
        [HOURS], pages, FakeLLMClient(outputs=[evidence("claim-2", "Todos os dias")]),
        settings=RETRIEVAL,
    )  # fmt: skip
    assert record.agent is not None
    assert (record.agent.outcome, record.agent.stop_reason) == ("fallback", "llm_error")
    assert record.agent.error == "LLMAPIError: down"
    assert record.model_dump(exclude={"agent"}) == fixed.model_dump(exclude={"agent"})


def test_a_plain_text_answer_falls_back() -> None:
    client = FakeLLMClient(
        outputs=[evidence("claim-1")],
        turns=[turn(content="The tower is closed on Mondays in January.")],
    )

    [record] = run(client)[0].claims

    assert record.agent is not None and record.agent.stop_reason == "no_submit"
    assert record.status == "none_found"  # never supported without evidence


def test_fetch_failure_is_a_tool_result_not_a_crash() -> None:
    import httpx

    routes_ = routes()
    routes_[NOTICES_URL] = httpx.ConnectError("refused")
    client = FakeLLMClient(
        outputs=[evidence("claim-1")],
        turns=[turn(tool("fetch_page", {"url": NOTICES_URL})), submit(assessment="insufficient")],
    )

    [record] = run(client, site=Site(routes_))[0].claims

    assert record.agent is not None and record.agent.outcome == "agent"
    assert json.loads(record.agent.tool_calls[0].result) == {
        "status": "failed",
        "reason": "network_error",
        "url": NOTICES_URL,
    }
