"""An offline official website with linked pages, for multi-page retrieval tests."""

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from roamly.domain import Claim
from roamly.places import PlaceCandidate, PlaceResolution
from roamly.web_fetch import WebsiteFetcher

PUBLIC_IP = "93.184.216.34"
FETCHED_AT = datetime(2026, 12, 8, 10, 0, tzinfo=UTC)
HOME = "https://www.torre.example/"
HOURS_URL = "https://www.torre.example/pt/horarios"
TICKETS_URL = "https://www.torre.example/pt/bilhetes"
GROUPS_URL = "https://www.torre.example/pt/bilhetes/grupos"

HOME_HTML = """<html><head><title>Torre Exemplo</title></head><body>
<nav>
  <a href="/pt/horarios#hoje">Horários</a>
  <a href="/pt/bilhetes">Bilhetes e preços</a>
  <a href="/pt/loja">Loja</a>
  <a href="/pt/noticias">Notícias</a>
  <a href="/pt/faq">FAQ</a>
  <a href="/pt/visitar">Visitar</a>
  <a href="/pt/horario-antigo">Horário antigo</a>
  <a href="/docs/horario.pdf">Horário (PDF)</a>
  <a href="https://tickets.other.example/comprar">Comprar bilhete</a>
  <a href="http://10.0.0.1/horarios">Horários internos</a>
  <a href="mailto:info@torre.example">Email</a>
</nav>
<h1>Torre Exemplo</h1>
<p>Bem-vindo à Torre Exemplo, um monumento barroco no centro da cidade.</p>
<p>Suba os 240 degraus e veja a cidade do alto.</p>
</body></html>"""

HOURS_HTML = """<html><head><title>Horários | Torre Exemplo</title></head><body>
<h2>Horário</h2>
<p>Todos os dias</p>
<p>09h00 às 19h00</p>
<p>Última entrada às 18h30</p>
<h2>Encerramento</h2>
<p>Encerrado a 25 de dezembro</p>
</body></html>"""

TICKETS_HTML = """<html><head><title>Bilhetes | Torre Exemplo</title></head><body>
<a href="/pt/horarios">Horários</a>
<a href="/pt/bilhetes/grupos">Reservas de grupos</a>
<h2>Preços</h2>
<p>Bilhete normal: 8 €</p>
<p>Crianças até 10 anos: grátis</p>
<h2>Compra</h2>
<p>Os bilhetes podem ser comprados online ou na bilheteira.</p>
</body></html>"""

GROUPS_HTML = """<html><head><title>Grupos | Torre Exemplo</title></head><body>
<h2>Reservas de grupos</h2>
<p>Grupos com mais de 10 pessoas devem reservar com antecedência.</p>
</body></html>"""


def html(content: str) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/html"}, content=content.encode())


def redirect(location: str) -> httpx.Response:
    return httpx.Response(302, headers={"location": location})


def default_routes() -> dict[str, httpx.Response | Exception]:
    return {
        "https://www.torre.example/robots.txt": httpx.Response(
            200,
            headers={"content-type": "text/plain"},
            content=b"User-agent: *\nDisallow: /pt/visitar\n",
        ),
        HOME: html(HOME_HTML),
        HOURS_URL: html(HOURS_HTML),
        TICKETS_URL: html(TICKETS_HTML),
        GROUPS_URL: html(GROUPS_HTML),
        # The FAQ moved to the hours page: a duplicate after the redirect.
        "https://www.torre.example/pt/faq": redirect("/pt/horarios"),
        # An old page that now redirects to another site.
        "https://www.torre.example/pt/horario-antigo": redirect("https://elsewhere.example/"),
    }


class Site:
    """MockTransport handler: routes by URL, 404 otherwise, and records requests."""

    def __init__(self, routes: dict[str, httpx.Response | Exception] | None = None) -> None:
        self.routes = default_routes() if routes is None else routes
        self.requests: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requests.append(url)
        response = self.routes.get(url)
        if response is None:
            return httpx.Response(404)
        if isinstance(response, Exception):
            raise response
        return response

    @property
    def pages(self) -> list[str]:
        return [url for url in self.requests if not url.endswith("/robots.txt")]


def make_fetcher(
    site: Site,
    *,
    addresses: dict[str, list[str]] | None = None,
    cache_dir: Path | None = None,
) -> WebsiteFetcher:
    def resolve(host: str, port: int) -> list[str]:
        return (addresses or {}).get(host, [PUBLIC_IP])

    return WebsiteFetcher(
        user_agent="RoamlyTest/0.1",
        cache_dir=cache_dir,
        transport=httpx.MockTransport(site),
        resolve=resolve,
        now=lambda: FETCHED_AT,
    )


def resolution(
    website: str | None = HOME, claim_ids: list[str] | None = None, **fields: Any
) -> PlaceResolution:
    place = PlaceCandidate(
        provider="nominatim",
        provider_id="way/1",
        name="Torre Exemplo",
        display_name="Torre Exemplo, Porto, Portugal",
        lat=41.1,
        lon=-8.6,
        areas=["Porto", "Portugal"],
        website=website,
    )
    defaults: dict[str, Any] = {"status": "resolved", "reason": "unique_match", "place": place}
    return PlaceResolution(
        place_name="Torre Exemplo",
        claim_ids=claim_ids or ["claim-1"],
        candidates=[place],
        **(defaults | fields),
    )


def claim(
    statement: str,
    claim_type: str = "opening_hours",
    claim_id: str = "claim-1",
    scope: list[str] | None = None,
) -> Claim:
    return Claim(
        id=claim_id,
        place_name="Torre Exemplo",
        claim_type=claim_type,  # type: ignore[arg-type]
        original_excerpt=statement,
        normalized_statement=statement,
        scope=scope or [],
    )


def ticking_clock(step: float) -> Callable[[], float]:
    now = [0.0]

    def clock() -> float:
        now[0] += step
        return now[0]

    return clock
