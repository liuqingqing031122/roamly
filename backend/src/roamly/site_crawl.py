"""Discover and fetch relevant pages of each place's official website (Phase 1).

The homepage is fetched as before (`web_fetch.fetch_homepage`). Its links are then
filtered and a few of them fetched:

- Scope: only http(s) links on the homepage's own host ("www." ignored). Every
  request, including each redirect hop, must stay in that scope (`out_of_scope`
  otherwise), on top of the fetcher's checks (public addresses only, default ports,
  no credentials, robots.txt, size and time limits).
- Relevance: a link is followed only if its text or URL path contains a visitor-
  information word (hours, tickets, reservations, closures, FAQ, ...; see
  `text_terms.LINK_TERMS`). Links to files (PDF, images, ...) are never followed.
- Limits: `max_extra_pages` linked pages per place, links up to `max_depth` steps from
  the homepage, the first `max_links_per_page` links of each page, and a time budget
  per site. Fetching is sequential.
- Duplicates: a URL is requested at most once per place, and a page whose final URL
  or text equals one already kept is dropped.

A failed linked page never affects the homepage: with no relevant links, or when every
linked page fails, the result is exactly the single-page result.
"""

import hashlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from posixpath import splitext
from typing import Literal
from urllib.parse import unquote, urlsplit

from pydantic import BaseModel, ConfigDict, Field

from roamly.places import PlaceResolution
from roamly.text_terms import LINK_TERMS, tokenize
from roamly.web_fetch import (
    FetchReason,
    PageLink,
    SourcePage,
    WebsiteFetcher,
    fetch_homepage,
    place_info,
)

logger = logging.getLogger(__name__)

# Linked documents that are not web pages.
_FILE_EXTENSIONS = frozenset(
    ".pdf .jpg .jpeg .png .gif .webp .svg .ico .zip .doc .docx .xls .xlsx .ppt .pptx "
    ".mp3 .mp4 .mov .avi .ics .css .js .json .xml .rss .txt .csv".split()
)


class CrawlSettings(BaseModel):
    """Limits of multi-page discovery; recorded in `pages.json`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_extra_pages: int = Field(default=4, ge=0, le=20)
    max_depth: int = Field(default=1, ge=1, le=3)
    max_links_per_page: int = Field(default=300, ge=1, le=5000)
    site_time_budget_seconds: float = Field(default=60.0, gt=0, le=600)


CrawlOutcome = Literal["fetched", "duplicate", "skipped", "failed", "not_attempted"]


class CrawlAttempt(BaseModel):
    """One relevant link of an official site and what happened to it."""

    place_name: str
    url: str
    found_on: str
    link_text: str
    depth: int
    relevance: int  # number of distinct visitor-information words in text and path
    outcome: CrawlOutcome
    # skipped/failed: the fetch reason; duplicate: "same_url" or "same_text";
    # not_attempted: "page_limit" or "time_budget".
    reason: FetchReason | Literal["same_url", "same_text", "page_limit", "time_budget"] | None = (
        None
    )
    final_url: str | None = None


class SiteLink(BaseModel):
    """A same-site link on a fetched official page (agent mode's link index)."""

    place_name: str
    url: str
    text: str
    found_on: str
    depth: int  # links followed from the homepage to reach `url`


def site_links(
    place_name: str,
    links: list[PageLink],
    found_on: str,
    depth: int,
    settings: CrawlSettings,
    scope: Callable[[str], bool],
) -> list[SiteLink]:
    """The in-scope, non-file links of one page (first `max_links_per_page`), deduplicated."""
    seen: set[str] = set()
    result = []
    for link in links[: settings.max_links_per_page]:
        if not scope(link.url) or is_file_link(link.url) or link.url in seen:
            continue
        seen.add(link.url)
        result.append(
            SiteLink(
                place_name=place_name, url=link.url, text=link.text, found_on=found_on, depth=depth
            )
        )
    return result


def site_host(url: str) -> str:
    host = (urlsplit(url).hostname or "").lower()
    return host.removeprefix("www.")


def site_scope(url: str) -> Callable[[str], bool]:
    """True for http(s) URLs on the same host as `url` ("www." ignored)."""
    host = site_host(url)

    def in_scope(candidate: str) -> bool:
        return urlsplit(candidate).scheme in ("http", "https") and site_host(candidate) == host

    return in_scope


def link_relevance(link: PageLink) -> int:
    """Distinct visitor-information words in the link text and the URL path."""
    path = unquote(urlsplit(link.url).path)
    words = set(tokenize(f"{link.text} {path.replace('-', ' ').replace('_', ' ')}"))
    return len(words & LINK_TERMS)


def is_file_link(url: str) -> bool:
    return splitext(urlsplit(url).path.lower())[1] in _FILE_EXTENSIONS


@dataclass
class _Candidate:
    link: PageLink
    found_on: str
    depth: int
    relevance: int
    order: int


def fetch_official_sites(
    resolutions: list[PlaceResolution],
    fetcher: WebsiteFetcher,
    settings: CrawlSettings,
    *,
    clock: Callable[[], float] = time.monotonic,
    links_out: list[SiteLink] | None = None,
) -> tuple[list[SourcePage], list[CrawlAttempt]]:
    """For each place, its homepage (as `fetch_official_websites`) followed by the
    linked pages that were fetched; and the log of every relevant link.

    With `links_out`, every same-site link of every fetched page is appended to it
    (agent mode: the links the agent may choose to fetch).
    """
    pages: list[SourcePage] = []
    attempts: list[CrawlAttempt] = []
    for resolution in resolutions:
        home, links = fetch_homepage(resolution, fetcher)
        pages.append(home)
        if home.status != "fetched":
            continue
        linked, log = _crawl(resolution, home, links, fetcher, settings, clock, links_out)
        pages += linked
        attempts += log
        logger.info("%s: %d linked pages", resolution.place_name, len(linked))
    return pages, attempts


def _crawl(
    resolution: PlaceResolution,
    home: SourcePage,
    links: list[PageLink],
    fetcher: WebsiteFetcher,
    settings: CrawlSettings,
    clock: Callable[[], float],
    links_out: list[SiteLink] | None = None,
) -> tuple[list[SourcePage], list[CrawlAttempt]]:
    assert home.final_url is not None
    scope = site_scope(home.final_url)
    known: set[str] = set()

    def keep_links(page_links: list[PageLink], found_on: str, depth: int) -> None:
        if links_out is None:
            return
        for item in site_links(resolution.place_name, page_links, found_on, depth, settings, scope):
            if item.url not in known:
                known.add(item.url)
                links_out.append(item)

    keep_links(links, home.final_url, 1)
    seen_urls = {u for u in (home.requested_url, home.final_url) if u}
    seen_texts = {_digest(home.text)}
    started = clock()
    order = 0
    frontier: list[_Candidate] = []

    def add_links(page_links: list[PageLink], found_on: str, depth: int) -> None:
        nonlocal order
        for link in page_links[: settings.max_links_per_page]:
            if not scope(link.url) or is_file_link(link.url) or link.url in seen_urls:
                continue
            if (relevance := link_relevance(link)) > 0:
                frontier.append(_Candidate(link, found_on, depth, relevance, order))
                order += 1

    add_links(links, home.final_url, 1)
    linked: list[SourcePage] = []
    log: list[CrawlAttempt] = []
    while frontier:
        # Nearest pages first, then the most relevant, then page order.
        frontier.sort(key=lambda c: (c.depth, -c.relevance, c.order))
        candidate = frontier.pop(0)
        if candidate.link.url in seen_urls:
            continue
        seen_urls.add(candidate.link.url)

        def record(
            outcome: CrawlOutcome,
            reason: object = None,
            final: str | None = None,
            candidate: _Candidate = candidate,
        ) -> None:
            log.append(
                CrawlAttempt(
                    place_name=resolution.place_name,
                    url=candidate.link.url,
                    found_on=candidate.found_on,
                    link_text=candidate.link.text,
                    depth=candidate.depth,
                    relevance=candidate.relevance,
                    outcome=outcome,
                    reason=reason,  # type: ignore[arg-type]
                    final_url=final,
                )
            )

        if len(linked) >= settings.max_extra_pages:
            record("not_attempted", "page_limit")
            continue
        if clock() - started > settings.site_time_budget_seconds:
            record("not_attempted", "time_budget")
            continue

        fetch, page_links = fetcher.fetch_with_links(candidate.link.url, scope=scope)
        if fetch.status != "fetched":
            record(fetch.status, fetch.reason, fetch.final_url)
            continue
        assert fetch.final_url is not None
        if fetch.final_url in seen_urls - {candidate.link.url}:
            record("duplicate", "same_url", fetch.final_url)
            continue
        if (digest := _digest(fetch.text)) in seen_texts:
            record("duplicate", "same_text", fetch.final_url)
            continue
        seen_urls.add(fetch.final_url)
        seen_texts.add(digest)
        record("fetched", None, fetch.final_url)
        linked.append(
            SourcePage(
                **place_info(resolution),
                **fetch.model_dump(),
                page_role="linked",
                found_on=candidate.found_on,
                link_text=candidate.link.text or None,
                depth=candidate.depth,
            )
        )
        keep_links(page_links, fetch.final_url, candidate.depth + 1)
        if candidate.depth < settings.max_depth:
            add_links(page_links, fetch.final_url, candidate.depth + 1)
    return linked, log


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
