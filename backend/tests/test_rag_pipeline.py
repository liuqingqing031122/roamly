"""The end-to-end run in multi-page retrieval mode (fake LLM, places, and websites)."""

import json
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel
from test_run_pipeline import EVIDENCE_BY_PAGE, PAGES, Harness, ScriptedLLM, Sites, load

from roamly.evidence import ExtractedEvidence, ExtractedEvidenceList
from roamly.evidence_cli import EvidenceFile
from roamly.llm import StructuredResponse, TokenUsage
from roamly.retrieval import RetrievalSettings
from roamly.run_pipeline import (
    RETRIEVAL_ENV,
    RunError,
    retrieval_mode_from_env,
    retrieval_settings,
)
from roamly.site_crawl import CrawlSettings
from roamly.verification_cli import VerificationFile
from roamly.web_fetch_cli import SourcePageFile

TOWER_HOURS = "https://torre.example/horarios"
# The tower's homepage has no hours, only a link to them.
LINKED_PAGES = PAGES | {
    "https://torre.example/": "<title>Clérigos</title><p>Bem-vindo à torre</p>"
    '<a href="/horarios">Horários</a> <a href="/loja">Loja</a>',
    TOWER_HOURS: "<title>Horários | Clérigos</title><p>Horários</p><p>Todos os dias</p>"
    "<p>09h00 às 19h00</p>",
}


class LinkedSites(Sites):
    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        self.requests.append(str(request.url))
        html = LINKED_PAGES.get(str(request.url))
        if html is None:
            return httpx.Response(404)
        return httpx.Response(200, headers={"content-type": "text/html"}, content=html.encode())


class TolerantLLM(ScriptedLLM):
    """Like ScriptedLLM, but finds no evidence on pages it has no answer for."""

    def complete_structured[T: BaseModel](
        self, *, system_prompt: str, user_prompt: str, response_model: type[T]
    ) -> StructuredResponse[T]:
        if response_model is ExtractedEvidenceList and not any(
            key in user_prompt for key in EVIDENCE_BY_PAGE
        ):
            self.calls.append(response_model.__name__)
            ids = [line.split('"')[3] for line in user_prompt.splitlines() if '"claim_id"' in line]
            output = ExtractedEvidenceList(
                results=[ExtractedEvidence(claim_id=i, excerpts=[]) for i in ids]
            )
            return StructuredResponse(output=output, usage=TokenUsage())  # type: ignore[arg-type]
        return super().complete_structured(
            system_prompt=system_prompt, user_prompt=user_prompt, response_model=response_model
        )


def multi_page(harness: Harness | None = None) -> Harness:
    harness = harness or Harness()
    harness.sites = LinkedSites()
    harness.services.fetcher_factory = harness.sites
    harness.services.crawl = CrawlSettings()
    harness.services.retrieval = RetrievalSettings()
    return harness


@pytest.fixture(autouse=True)
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Default cache directories are relative; keep them inside the test directory."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    return tmp_path / "run"


def test_multi_page_run_cites_the_linked_page(run_dir: Path) -> None:
    harness = multi_page()
    result = harness.run(run_dir)

    pages = load(run_dir / "pages.json", SourcePageFile)
    assert pages.crawl == CrawlSettings()
    assert TOWER_HOURS in [p.final_url for p in pages.pages if p.page_role == "linked"]
    assert "https://torre.example/loja" not in harness.sites.requests  # not relevant

    evidence = load(run_dir / "evidence.json", EvidenceFile)
    assert evidence.retrieval == RetrievalSettings()
    tower = next(c for c in evidence.claims if c.claim_id == "claim-3")
    assert [str(e.source_url) for e in tower.evidence] == [TOWER_HOURS]
    assert tower.retrieval is not None and TOWER_HOURS in tower.retrieval.pages_searched

    verification = load(run_dir / "verification.json", VerificationFile)
    tower_verdict = next(c for c in verification.claims if c.claim_id == "claim-3")
    assert (tower_verdict.verdict, tower_verdict.source_urls) == ("supported", [TOWER_HOURS])
    assert TOWER_HOURS in result.report_path.read_text(encoding="utf-8")
    assert any("linked pages" in line for line in harness.lines)


def test_single_page_run_cannot_see_the_linked_page(run_dir: Path) -> None:
    harness = Harness(llm=TolerantLLM())
    harness.sites = LinkedSites()
    harness.services.fetcher_factory = harness.sites
    harness.run(run_dir)

    evidence = load(run_dir / "evidence.json", EvidenceFile)
    assert evidence.retrieval is None and evidence.pages.crawl is None
    tower = next(c for c in evidence.claims if c.claim_id == "claim-3")
    # The homepage has no hours: the baseline has nothing to show for the claim.
    assert tower.status == "none_found"
    assert TOWER_HOURS not in harness.sites.requests


def test_other_verdicts_match_the_single_page_run(tmp_path: Path) -> None:
    """On one-page sites, multi-page retrieval reaches the same verdicts here."""
    single = Harness().run(tmp_path / "single")
    harness = Harness()
    harness.services.crawl = CrawlSettings()
    harness.services.retrieval = RetrievalSettings()
    multi = harness.run(tmp_path / "multi")

    def verdicts(result) -> dict:  # type: ignore[no-untyped-def]
        return {c.claim_id: (c.status, c.verdict) for c in result.verification.claims}

    assert verdicts(multi) == verdicts(single)


def test_resume_refuses_another_retrieval_mode(run_dir: Path) -> None:
    multi_page().run(run_dir)

    single = Harness()
    with pytest.raises(RunError, match="multi-page retrieval mode.*single-page"):
        single.run(run_dir, resume=True)

    harness = multi_page()
    harness.run(run_dir, resume=True)
    assert "      reused evidence.json" in harness.lines  # the same mode resumes


def test_resume_refuses_changed_retrieval_settings(run_dir: Path) -> None:
    multi_page().run(run_dir)
    harness = multi_page()
    harness.services.retrieval = RetrievalSettings(top_k=2)

    with pytest.raises(RunError, match="evidence.json was made with other retrieval settings"):
        harness.run(run_dir, resume=True)


def test_old_single_page_files_still_load(run_dir: Path) -> None:
    Harness().run(run_dir)
    data = json.loads((run_dir / "pages.json").read_text(encoding="utf-8"))
    for key in ("crawl", "crawl_log"):
        data.pop(key)
    for page in data["pages"]:
        for key in ("page_role", "found_on", "link_text", "depth"):
            page.pop(key)

    pages = SourcePageFile.model_validate(data)
    assert pages.crawl is None
    assert all(p.page_role == "homepage" for p in pages.pages)


def test_retrieval_mode_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(RETRIEVAL_ENV, raising=False)
    assert retrieval_mode_from_env() == "multi-page"
    monkeypatch.setenv(RETRIEVAL_ENV, "single-page")
    assert retrieval_mode_from_env() == "single-page"
    monkeypatch.setenv(RETRIEVAL_ENV, "rag")
    with pytest.raises(ValueError, match=RETRIEVAL_ENV):
        retrieval_mode_from_env()
    assert retrieval_settings("single-page") == {"crawl": None, "retrieval": None, "agent": None}
