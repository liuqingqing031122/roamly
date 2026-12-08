from pathlib import Path

import httpx
import pytest
from rag_support import (
    GROUPS_URL,
    HOME,
    HOURS_URL,
    TICKETS_URL,
    Site,
    default_routes,
    html,
    make_fetcher,
    redirect,
    resolution,
    ticking_clock,
)

from roamly.site_crawl import (
    CrawlSettings,
    fetch_official_sites,
    is_file_link,
    link_relevance,
    site_scope,
)
from roamly.web_fetch import PageLink, extract_links, fetch_official_websites


def crawl(site: Site, settings: CrawlSettings | None = None, **kwargs):  # type: ignore[no-untyped-def]
    fetcher = make_fetcher(site, addresses=kwargs.pop("addresses", None))
    return fetch_official_sites([resolution()], fetcher, settings or CrawlSettings(), **kwargs)


# --- Links --------------------------------------------------------------------------


def test_extract_links_resolves_and_cleans_urls() -> None:
    page = (
        '<a href="/pt/horarios#hoje">Horários</a>'
        '<a href="horarios">Again</a>'
        '<a href="mailto:x@example.com">Mail</a><a href="tel:+351">Call</a>'
        '<a href="javascript:void(0)">JS</a><a href="https://user:pw@example.com/">Creds</a>'
        '<a href="https://example.com:8080/">Port</a>'
        '<a href="/bilhetes" aria-label="Bilhetes"><svg></svg></a>'
        "<script><a href='/hidden'>x</a></script>"
    )
    links = extract_links(page, "https://www.torre.example/pt/")

    assert links == [
        PageLink("https://www.torre.example/pt/horarios", "Horários"),
        PageLink("https://www.torre.example/bilhetes", "Bilhetes"),
    ]


@pytest.mark.parametrize(
    ("url", "text", "relevant"),
    [
        ("https://x.example/pt/horarios", "Horários", True),
        ("https://x.example/en/opening-hours", "", True),  # the path alone
        ("https://x.example/pt/bilhetes", "Bilhetes e preços", True),
        ("https://x.example/fr/infos-pratiques", "Infos pratiques", True),
        ("https://x.example/faq", "FAQ", True),
        ("https://x.example/pt/loja", "Loja", False),
        ("https://x.example/pt/noticias", "Notícias", False),
        ("https://x.example/en/", "English", False),
        ("https://x.example/pt/agenda", "Todos os dias", False),  # too generic alone
    ],
)
def test_link_relevance(url: str, text: str, relevant: bool) -> None:
    assert (link_relevance(PageLink(url, text)) > 0) is relevant


def test_scope_is_the_same_host_ignoring_www() -> None:
    in_scope = site_scope("https://www.torre.example/pt/")

    assert in_scope("https://torre.example/pt/horarios")
    assert in_scope("http://www.torre.example/faq")
    assert not in_scope("https://tickets.torre.example/")  # another subdomain
    assert not in_scope("https://torre.example.evil.com/")
    assert not in_scope("ftp://www.torre.example/")
    assert is_file_link("https://torre.example/docs/Horario.PDF")
    assert not is_file_link("https://torre.example/pt/horarios")


# --- Discovery ---------------------------------------------------------------------


def test_relevant_linked_pages_are_fetched_after_the_homepage() -> None:
    site = Site()
    pages, log = crawl(site)

    assert [(p.page_role, p.final_url) for p in pages] == [
        ("homepage", HOME),
        ("linked", TICKETS_URL),  # two link words: most relevant first
        ("linked", HOURS_URL),
    ]
    tickets = pages[1]
    assert tickets.status == "fetched"
    assert (tickets.found_on, tickets.link_text, tickets.depth) == (HOME, "Bilhetes e preços", 1)
    assert tickets.title == "Bilhetes | Torre Exemplo"
    assert tickets.claim_ids == ["claim-1"]  # the place's claims, as on the homepage
    assert tickets.place_name == "Torre Exemplo" and tickets.website == HOME

    outcomes = {a.url: (a.outcome, a.reason) for a in log}
    assert outcomes == {
        TICKETS_URL: ("fetched", None),
        HOURS_URL: ("fetched", None),
        "https://www.torre.example/pt/faq": ("duplicate", "same_url"),
        "https://www.torre.example/pt/visitar": ("skipped", "robots_disallowed"),
        "https://www.torre.example/pt/horario-antigo": ("skipped", "out_of_scope"),
    }


def test_irrelevant_unsafe_and_offsite_links_are_never_requested() -> None:
    site = Site()
    crawl(site)

    requested = " ".join(site.requests)
    for never in ("/pt/loja", "/pt/noticias", ".pdf", "tickets.other.example", "10.0.0.1"):
        assert never not in requested
    # The off-site redirect target is refused before any request to it.
    assert "elsewhere.example" not in requested
    # The page that robots.txt disallows is never requested.
    assert "https://www.torre.example/pt/visitar" not in site.requests


def test_page_limit() -> None:
    site = Site()
    pages, log = crawl(site, CrawlSettings(max_extra_pages=1))

    assert [p.final_url for p in pages] == [HOME, TICKETS_URL]
    not_attempted = [a.url for a in log if a.outcome == "not_attempted"]
    assert HOURS_URL in not_attempted
    assert all(a.reason == "page_limit" for a in log if a.outcome == "not_attempted")
    assert HOURS_URL not in site.requests


def test_zero_extra_pages_is_the_single_page_result() -> None:
    site = Site()
    pages, _ = crawl(site, CrawlSettings(max_extra_pages=0))
    baseline = fetch_official_websites([resolution()], make_fetcher(Site()))

    assert [p.model_dump() for p in pages] == [p.model_dump() for p in baseline]


def test_depth_limit() -> None:
    shallow, _ = crawl(Site())
    deep, log = crawl(Site(), CrawlSettings(max_depth=2))

    assert GROUPS_URL not in [p.final_url for p in shallow]
    [groups] = [p for p in deep if p.final_url == GROUPS_URL]
    assert (groups.depth, groups.found_on, groups.link_text) == (
        2,
        TICKETS_URL,
        "Reservas de grupos",
    )


def test_time_budget_stops_further_requests() -> None:
    site = Site()
    pages, log = crawl(site, CrawlSettings(site_time_budget_seconds=1.5), clock=ticking_clock(1.0))

    assert [p.final_url for p in pages] == [HOME, TICKETS_URL]
    assert {a.reason for a in log if a.outcome == "not_attempted"} == {"time_budget"}


def test_failed_linked_pages_do_not_affect_the_others() -> None:
    routes = default_routes()
    routes[TICKETS_URL] = httpx.Response(500)
    routes[HOURS_URL] = httpx.ConnectError("refused")
    site = Site(routes)
    pages, log = crawl(site)

    assert [(p.page_role, p.status) for p in pages] == [("homepage", "fetched")]
    outcomes = {a.url: (a.outcome, a.reason) for a in log}
    assert outcomes[TICKETS_URL] == ("failed", "http_error")
    assert outcomes[HOURS_URL] == ("failed", "network_error")


def test_same_text_under_another_url_is_a_duplicate() -> None:
    routes = default_routes()
    routes["https://www.torre.example/pt/visitar"] = html(
        routes[HOURS_URL].content.decode()  # type: ignore[union-attr]
    )
    routes["https://www.torre.example/robots.txt"] = httpx.Response(404)
    pages, log = crawl(Site(routes))

    assert [p.final_url for p in pages].count(HOURS_URL) == 1
    [visit] = [a for a in log if a.url.endswith("/pt/visitar")]
    assert (visit.outcome, visit.reason) == ("duplicate", "same_text")


def test_linked_page_on_a_private_address_is_refused() -> None:
    routes = default_routes()
    home = routes[HOME].content.decode()  # type: ignore[union-attr]
    routes[HOME] = html(
        home.replace('href="/pt/horarios#hoje"', 'href="https://torre.example/pt/horarios"')
    )
    site = Site(routes)
    pages, log = crawl(site, addresses={"torre.example": ["127.0.0.1"]})

    [hours] = [a for a in log if a.url == "https://torre.example/pt/horarios"]
    assert (hours.outcome, hours.reason) == ("failed", "unsafe_url")
    assert "https://torre.example/pt/horarios" not in site.requests


def test_redirect_to_another_site_is_refused_even_from_the_cache(tmp_path: Path) -> None:
    # A homepage fetch (no scope) caches a URL that redirects off-site...
    routes = {
        **default_routes(),
        "https://www.torre.example/pt/horarios": redirect("https://other.example/h"),
    }
    routes["https://other.example/robots.txt"] = httpx.Response(404)
    routes["https://other.example/h"] = html("<p>Horário</p>")
    fetcher = make_fetcher(Site(routes), cache_dir=tmp_path)
    assert fetcher.fetch(HOURS_URL).final_url == "https://other.example/h"

    # ...which a crawl of the official site still refuses.
    page, links = fetcher.fetch_with_links(HOURS_URL, scope=site_scope(HOME))
    assert (page.status, page.reason, links) == ("skipped", "out_of_scope", [])


def test_homepage_failure_or_unresolved_place_means_no_crawl() -> None:
    site = Site({HOME: httpx.Response(503)})
    fetcher = make_fetcher(site)
    unresolved = resolution(status="unresolved", reason="no_match", place=None)
    no_site = resolution(website=None)

    pages, log = fetch_official_sites([resolution(), unresolved, no_site], fetcher, CrawlSettings())

    assert [(p.page_role, p.status, p.reason) for p in pages] == [
        ("homepage", "failed", "http_error"),
        ("homepage", "skipped", "place_not_resolved"),
        ("homepage", "skipped", "no_website"),
    ]
    assert log == []
    assert site.pages == [HOME]


@pytest.mark.parametrize(
    "field", [{"max_extra_pages": 21}, {"max_depth": 0}, {"site_time_budget_seconds": 0}]
)
def test_settings_have_bounds(field: dict) -> None:
    with pytest.raises(ValueError):
        CrawlSettings(**field)
