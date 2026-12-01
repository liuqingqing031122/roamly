import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from roamly.cli import CLIError
from roamly.evidence import ExtractedEvidence, ExtractedEvidenceList
from roamly.evidence_cli import EvidenceFile
from roamly.extraction import ExtractedClaim, ExtractedClaims, ExtractionResult
from roamly.llm import LLMAPIError, LLMError, StructuredResponse, TokenUsage
from roamly.places import FakePlaceSearch, PlaceCandidate
from roamly.places_cli import PlaceResolutionFile
from roamly.places_confirm import main as confirm_main
from roamly.report import display_label
from roamly.run_pipeline import (
    STEPS,
    ConfirmationCancelled,
    ConfirmationRequired,
    LLMIdentity,
    RunError,
    RunManifest,
    RunResult,
    Services,
    StageError,
    configured_llm_from_env,
    default_run_dir,
    run_pipeline,
)
from roamly.verification import LLMVerification
from roamly.verification_cli import VerificationFile
from roamly.web_fetch import WebsiteFetcher
from roamly.web_fetch_cli import SourcePageFile

GUIDE = Path(__file__).parent / "fixtures" / "porto_guide.txt"
DESTINATION = "Porto, Portugal"
NOW = datetime(2026, 12, 1, 9, 30, tzinfo=UTC)

# --- Fake LLM -------------------------------------------------------------------

EXTRACTED = ExtractedClaims(
    claims=[
        ExtractedClaim(
            place_name="Lello Bookshop",
            claim_type="reservation",
            assertion_kind="policy",
            original_excerpt="Entry requires a ticket bought online in advance",
            normalized_statement="Entry to Lello Bookshop requires a ticket bought online.",
        ),
        ExtractedClaim(
            place_name="Lello Bookshop",
            claim_type="opening_hours",
            assertion_kind="policy",
            original_excerpt="the bookshop opens at 9am every day",
            normalized_statement="Lello Bookshop opens at 9am every day.",
            scope=["every day"],
        ),
        ExtractedClaim(
            place_name="Torre dos Clérigos",
            claim_type="opening_hours",
            assertion_kind="policy",
            original_excerpt="The tower is open daily from 9am to 7pm.",
            normalized_statement="Torre dos Clérigos is open daily from 9am to 7pm.",
            scope=["daily"],
        ),
        ExtractedClaim(
            place_name="Majestic Café",
            claim_type="reservation",
            assertion_kind="policy",
            original_excerpt="accepts reservations for groups only",
            normalized_statement="Majestic Café accepts reservations for groups only.",
        ),
        ExtractedClaim(
            place_name="Majestic Café",
            claim_type="closure",
            assertion_kind="policy",
            original_excerpt="It is closed on Sundays.",
            normalized_statement="Majestic Café is closed on Sundays.",
            scope=["on Sundays"],
        ),
    ]
)

EVIDENCE_BY_PAGE = {
    "Comprar Bilhete": ExtractedEvidenceList(
        results=[
            ExtractedEvidence(claim_id="claim-1", excerpts=["Comprar Bilhete"]),
            ExtractedEvidence(claim_id="claim-2", excerpts=["aberto diariamente, 09:00 – 19:30"]),
        ]
    ),
    "Todos os dias": ExtractedEvidenceList(
        results=[ExtractedEvidence(claim_id="claim-3", excerpts=["Todos os dias\n09h00 às 19h00"])]
    ),
    "Segunda a Sábado": ExtractedEvidenceList(
        results=[
            ExtractedEvidence(claim_id="claim-4", excerpts=[]),
            ExtractedEvidence(
                claim_id="claim-5",
                excerpts=["★ Aberto de Segunda a Sábado das 9:00h às 23:00h ★"],
            ),
        ]
    ),
}

INFERENCE = (
    "The café is open Monday to Saturday, which implies it is closed on Sunday; this "
    "inference assumes the listed days are the complete schedule."
)
VERDICTS = {
    "claim-1": LLMVerification(
        claim_id="claim-1",
        verdict="insufficient_evidence",
        explanation="Tickets are sold, but nothing says they must be bought online.",
        evidence_ids=["claim-1-ev-1"],
    ),
    "claim-2": LLMVerification(
        claim_id="claim-2",
        verdict="supported",
        explanation="The site says it opens daily at 09:00.",
        evidence_ids=["claim-2-ev-1"],
    ),
    "claim-3": LLMVerification(
        claim_id="claim-3",
        verdict="supported",
        explanation="Open every day from 09h00 to 19h00.",
        evidence_ids=["claim-3-ev-1"],
    ),
    "claim-5": LLMVerification(
        claim_id="claim-5",
        verdict="supported",
        explanation=INFERENCE,
        evidence_ids=["claim-5-ev-1"],
    ),
}


SCRIPTED_LLM = LLMIdentity(provider="fake", model="scripted")


class ScriptedLLM:
    """Answers each kind of request from fixed data and records the kinds requested."""

    settings = {"provider": "fake", "model": "scripted"}

    def __init__(self, fail: dict[str, Exception] | None = None) -> None:
        self.fail = fail or {}
        self.calls: list[str] = []

    def complete_structured[T: BaseModel](
        self, *, system_prompt: str, user_prompt: str, response_model: type[T]
    ) -> StructuredResponse[T]:
        self.calls.append(response_model.__name__)
        output: BaseModel
        if response_model is ExtractedClaims:
            key, output = "extraction", EXTRACTED
        elif response_model is ExtractedEvidenceList:
            key = next(k for k in EVIDENCE_BY_PAGE if k in user_prompt)
            output = EVIDENCE_BY_PAGE[key]
        else:
            claim = json.loads(user_prompt.split("<claim>\n")[1].split("\n</claim>")[0])
            key = claim["claim_id"]
            output = VERDICTS[key]
        if key in self.fail:
            raise self.fail[key]
        assert isinstance(output, response_model)
        return StructuredResponse(output=output, usage=TokenUsage())


# --- Fake places and websites ---------------------------------------------------


def candidate(name: str, provider_id: str, website: str | None) -> PlaceCandidate:
    return PlaceCandidate(
        provider="nominatim",
        provider_id=provider_id,
        name=name,
        display_name=f"{name}, Porto, Portugal",
        lat=41.15,
        lon=-8.61,
        areas=["Porto", "Portugal"],
        website=website,
    )


LELLO = candidate("Livraria Lello", "node/1", "https://lello.example/")
TORRE = candidate("Torre dos Clérigos", "node/2", "https://torre.example/")
MAJESTIC = candidate("Majestic Café", "node/3", "https://cafe.example/")
MAJESTIC_OTHER = candidate("Majestic Café", "node/4", None)

SEARCH_RESULTS: dict[str, Any] = {
    "Lello Bookshop": [],  # unresolved: no_match
    "Livraria Lello": [LELLO],
    "Torre dos Clérigos": [TORRE],  # resolved automatically
    "Majestic Café": [MAJESTIC, MAJESTIC_OTHER],  # ambiguous
}

PAGES = {
    "https://lello.example/": "<title>Livraria Lello</title><p>Comprar Bilhete</p>"
    "<p>aberto diariamente, 09:00 – 19:30</p>",
    "https://torre.example/": "<title>Clérigos</title><p>Horários</p><p>Todos os dias</p>"
    "<p>09h00 às 19h00</p>",
    "https://cafe.example/": "<title>Majestic Café</title>"
    "<p>★ Aberto de Segunda a Sábado das 9:00h às 23:00h ★</p>",
}

# Lello: search "Livraria Lello" and take it; Majestic: take the first candidate.
CONFIRM_ALL = ["s", "Livraria Lello", "1", "y", "1", "y"]


class Sites:
    def __init__(self) -> None:
        self.requests: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        self.requests.append(str(request.url))
        html = PAGES[str(request.url)]
        return httpx.Response(200, headers={"content-type": "text/html"}, content=html.encode())

    def __call__(self, cache_dir: Path | None, refresh: bool) -> WebsiteFetcher:
        return WebsiteFetcher(
            user_agent="RoamlyTest/0.1",
            cache_dir=cache_dir,
            refresh=refresh,
            transport=httpx.MockTransport(self.handler),
            resolve=lambda host, port: ["93.184.216.34"],
            now=lambda: datetime(2026, 11, 26, 13, 57, tzinfo=UTC),
        )


class Answers:
    """Terminal input: the given answers, then end of input (which cancels)."""

    def __init__(self, answers: Iterable[str]) -> None:
        self.answers = list(answers)
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)


class Harness:
    def __init__(
        self,
        answers: Iterable[str] = CONFIRM_ALL,
        *,
        interactive: bool = True,
        llm: ScriptedLLM | None = None,
        search_results: dict[str, Any] | None = None,
    ) -> None:
        self.llm = llm or ScriptedLLM()
        self.search = FakePlaceSearch(results=search_results or SEARCH_RESULTS)
        self.sites = Sites()
        self.answers = Answers(answers)
        self.lines: list[str] = []
        self.services = Services(
            client_factory=lambda: self.llm,  # type: ignore[arg-type, return-value]
            search_factory=lambda cache_dir: self.search,
            fetcher_factory=self.sites,
            input_fn=self.answers,
            interactive=interactive,
            configured_llm=lambda: self.configured,
        )
        self.configured = SCRIPTED_LLM

    def run(
        self,
        run_dir: Path,
        *,
        resume: bool = False,
        use_cache: bool = True,
        guide: Path = GUIDE,
        destination: str = DESTINATION,
    ) -> RunResult:
        return run_pipeline(
            guide,
            destination,
            run_dir,
            self.services,
            resume=resume,
            use_cache=use_cache,
            say=self.lines.append,
            now=lambda: NOW,
        )


@pytest.fixture(autouse=True)
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Default cache directories are relative; keep them inside the test directory."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    return tmp_path / "runs" / "porto"


def load(path: Path, model: type[BaseModel]) -> Any:
    return model.model_validate_json(path.read_text(encoding="utf-8"))


STAGE_FILES = [
    "extraction.json",
    "places.json",
    "places.confirmed.json",
    "pages.json",
    "evidence.json",
    "verification.json",
]


# --- Full run -------------------------------------------------------------------


def test_full_run_writes_every_stage_and_the_report(run_dir: Path) -> None:
    harness = Harness()

    result = harness.run(run_dir)

    assert sorted(p.name for p in run_dir.iterdir()) == sorted(
        ["run.json", "guide.txt", *STAGE_FILES, "report.md"]
    )
    assert result.report_path == run_dir / "report.md"
    assert result.reused == []
    # One extraction call, one evidence call per fetched page, one verification call
    # per claim with evidence (claim-4 has none).
    assert harness.llm.calls == [
        "ExtractedClaims",
        *["ExtractedEvidenceList"] * 3,
        *["LLMVerification"] * 4,
    ]
    assert harness.search.calls == [
        ("Lello Bookshop", DESTINATION),
        ("Torre dos Clérigos", DESTINATION),
        ("Majestic Café", DESTINATION),
        ("Livraria Lello", DESTINATION),
    ]
    assert harness.sites.requests == list(PAGES)
    progress = [line for line in harness.lines if line.startswith("[")]
    assert progress == [f"[{n}/7] {title}..." for n, title in enumerate(STEPS, start=1)]

    verification = result.verification
    assert [(c.claim_id, c.status, c.verdict) for c in verification.claims] == [
        ("claim-1", "completed", "insufficient_evidence"),
        ("claim-2", "completed", "supported"),
        ("claim-3", "completed", "supported"),
        ("claim-4", "completed", "insufficient_evidence"),
        ("claim-5", "completed", "supported"),
    ]


def test_stage_files_chain_into_each_other(run_dir: Path) -> None:
    Harness().run(run_dir)

    extraction = load(run_dir / "extraction.json", ExtractionResult)
    places = load(run_dir / "places.json", PlaceResolutionFile)
    confirmed = load(run_dir / "places.confirmed.json", PlaceResolutionFile)
    pages = load(run_dir / "pages.json", SourcePageFile)
    evidence = load(run_dir / "evidence.json", EvidenceFile)
    verification = load(run_dir / "verification.json", VerificationFile)

    assert places.extraction == extraction
    assert places.destination == DESTINATION
    assert confirmed.extraction == extraction
    assert pages.places == confirmed
    assert evidence.pages == pages
    assert verification.evidence == evidence
    assert [r.reason for r in places.resolutions] == [
        "no_match",
        "unique_match",
        "multiple_matches",
    ]
    assert [r.reason for r in confirmed.resolutions] == [
        "manually_confirmed",
        "unique_match",
        "manually_confirmed",
    ]
    assert confirmed.resolutions[0].confirmation is not None
    assert confirmed.resolutions[0].confirmation.search_name == "Livraria Lello"


def test_original_guide_and_claim_excerpts_are_kept(run_dir: Path) -> None:
    Harness().run(run_dir)

    guide_text = GUIDE.read_text(encoding="utf-8")
    assert (run_dir / "guide.txt").read_bytes() == guide_text.encode("utf-8")
    manifest = load(run_dir / "run.json", RunManifest)
    assert manifest.guide_name == "porto_guide.txt"
    assert manifest.destination == DESTINATION
    verification = load(run_dir / "verification.json", VerificationFile)
    claims = verification.evidence.pages.places.extraction.claims
    assert [c.id for c in claims] == [f"claim-{n}" for n in range(1, 6)]
    for claim in claims:
        assert " ".join(claim.original_excerpt.split()) in " ".join(guide_text.split())
    # The guide's line break inside an excerpt is kept as in the source.
    assert claims[0].original_excerpt == "Entry requires a ticket bought\nonline in advance"


def test_report_matches_the_verification_results(run_dir: Path) -> None:
    result = Harness().run(run_dir)

    report = (run_dir / "report.md").read_text(encoding="utf-8")
    headings = [line for line in report.splitlines() if line.startswith("### ")]
    claims = result.verification.claims
    assert headings == [
        f"### {n}. {c.place_name}: {display_label(c)}" for n, c in enumerate(claims, start=1)
    ]
    assert "| Supported | 3 |" in report
    assert "| Unable to Verify | 2 |" in report
    assert "- **Destination:** Porto, Portugal" in report
    assert "- **Report generated:** 2026-12-01 09:30 UTC" in report
    assert "- **Website evidence retrieved:** 2026-11-26 13:57 UTC" in report
    assert INFERENCE in report


# --- Place confirmation ---------------------------------------------------------


def test_skipped_places_are_not_fetched_and_claims_are_not_verified(run_dir: Path) -> None:
    # Lello: skip. Majestic: choose 1, decline, then skip.
    harness = Harness(["k", "1", "n", "k"])

    result = harness.run(run_dir)

    confirmed = load(run_dir / "places.confirmed.json", PlaceResolutionFile)
    assert [r.status for r in confirmed.resolutions] == ["unresolved", "resolved", "ambiguous"]
    assert harness.sites.requests == ["https://torre.example/"]
    assert [(c.status, c.verdict, c.evidence_reason) for c in result.verification.claims] == [
        ("not_verified", None, "place_not_resolved"),
        ("not_verified", None, "place_not_resolved"),
        ("completed", "supported", None),
        ("not_verified", None, "place_not_resolved"),
        ("not_verified", None, "place_not_resolved"),
    ]
    report = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "| Not Verified | 4 |" in report


@pytest.mark.parametrize("answers", [["q"], ["s", "Livraria Lello", "1", "y"]])
def test_cancelled_confirmation_stops_before_fetching(answers: list[str], run_dir: Path) -> None:
    # "q" quits; the second case ends the input before the Majestic question (EOF).
    harness = Harness(answers)

    with pytest.raises(ConfirmationCancelled, match="no report was written"):
        harness.run(run_dir)

    assert sorted(p.name for p in run_dir.iterdir()) == [
        "extraction.json",
        "guide.txt",
        "places.json",
        "run.json",
    ]
    assert harness.sites.requests == []


def test_keyboard_interrupt_during_confirmation_cancels(run_dir: Path) -> None:
    harness = Harness()

    def interrupt(prompt: str) -> str:
        raise KeyboardInterrupt

    harness.services.input_fn = interrupt

    with pytest.raises(ConfirmationCancelled):
        harness.run(run_dir)
    assert not (run_dir / "places.confirmed.json").exists()


def test_non_interactive_run_stops_and_asks_for_confirmation(run_dir: Path) -> None:
    harness = Harness(interactive=False)

    with pytest.raises(ConfirmationRequired) as excinfo:
        harness.run(run_dir)

    message = str(excinfo.value)
    assert "2 place(s) need manual confirmation: Lello Bookshop, Majestic Café" in message
    assert f"roamly-confirm {run_dir / 'places.json'}" in message
    assert harness.answers.prompts == []  # nothing was accepted automatically
    assert harness.sites.requests == []
    assert not (run_dir / "places.confirmed.json").exists()


def test_confirming_with_roamly_confirm_and_resuming(run_dir: Path) -> None:
    harness = Harness(interactive=False)
    with pytest.raises(ConfirmationRequired):
        harness.run(run_dir)

    code = confirm_main(
        [str(run_dir / "places.json"), "--no-cache"],
        search_factory=lambda cache_dir: harness.search,
        input_fn=Answers(CONFIRM_ALL),
    )
    assert code == 0
    result = harness.run(run_dir, resume=True)

    assert result.reused == ["extraction.json", "places.json", "places.confirmed.json"]
    assert [c.status for c in result.verification.claims] == ["completed"] * 5


def test_non_interactive_run_without_pending_places_completes(run_dir: Path) -> None:
    lello = candidate("Lello Bookshop", "node/1", "https://lello.example/")
    results = {**SEARCH_RESULTS, "Lello Bookshop": [lello], "Majestic Café": [MAJESTIC]}
    harness = Harness(interactive=False, search_results=results)

    result = harness.run(run_dir)

    assert "      nothing to confirm" in harness.lines
    assert load(run_dir / "places.confirmed.json", PlaceResolutionFile) == load(
        run_dir / "places.json", PlaceResolutionFile
    )
    assert result.report_path.exists()


def test_step_2_tells_whether_unresolved_places_have_candidates(run_dir: Path) -> None:
    # Torre comes back under its English name: unresolved, but with a candidate.
    results = {**SEARCH_RESULTS, "Torre dos Clérigos": [candidate("Clérigos Tower", "w/2", None)]}
    harness = Harness(["k", "k", "k"], search_results=results)

    harness.run(run_dir)

    assert "      3 places (0 resolved, 1 ambiguous, 2 unresolved)" in harness.lines
    assert "      unresolved: 1 with candidates to review, 1 without candidates" in harness.lines


def test_step_2_has_no_unresolved_line_when_nothing_is_unresolved(run_dir: Path) -> None:
    lello = candidate("Lello Bookshop", "node/1", "https://lello.example/")
    harness = Harness(search_results={**SEARCH_RESULTS, "Lello Bookshop": [lello]})

    harness.run(run_dir)

    assert not [line for line in harness.lines if "unresolved:" in line]


@pytest.mark.parametrize(("use_cache", "hint"), [(True, True), (False, False)])
def test_confirmation_hints_are_the_same_as_in_roamly_confirm(
    use_cache: bool, hint: bool, run_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    harness = Harness(["s", "Lello Bookshop", "s", "Livraria Lello", "1", "y", "1", "y"])

    harness.run(run_dir, use_cache=use_cache)

    out = capsys.readouterr().out
    assert "  No candidates found.\n  Tip: Try a local name" in out
    assert ("This name was already searched" in out) is hint
    assert "No candidates found for 'Lello Bookshop'." in out


# --- Failures -------------------------------------------------------------------


def test_extraction_failure_keeps_the_run_files(run_dir: Path) -> None:
    secret = "provider detail with sk-secret-value"
    harness = Harness(llm=ScriptedLLM(fail={"extraction": LLMAPIError(secret, status_code=500)}))

    with pytest.raises(StageError) as excinfo:
        harness.run(run_dir)

    assert excinfo.value.step == 1
    assert str(excinfo.value) == (
        "Step 1/7 (extracting claims) failed: the LLM call failed: LLMAPIError (HTTP 500)"
    )
    assert secret not in str(excinfo.value)
    assert sorted(p.name for p in run_dir.iterdir()) == ["guide.txt", "run.json"]


def test_missing_api_key_fails_step_1(run_dir: Path) -> None:
    harness = Harness()

    def no_key() -> Any:
        raise CLIError("Environment variable ROAMLY_LLM_API_KEY is not set")

    harness.services.client_factory = no_key

    with pytest.raises(StageError, match="Step 1/7 .*ROAMLY_LLM_API_KEY is not set"):
        harness.run(run_dir)


def test_fetch_setup_failure_keeps_earlier_files_and_resume_continues(run_dir: Path) -> None:
    harness = Harness()
    working_fetcher = harness.services.fetcher_factory

    def broken(cache_dir: Path | None, refresh: bool) -> WebsiteFetcher:
        raise CLIError("ROAMLY_FETCH_USER_AGENT: A User-Agent is required")

    harness.services.fetcher_factory = broken
    with pytest.raises(StageError, match="Step 4/7 .*User-Agent is required"):
        harness.run(run_dir)
    assert (run_dir / "places.confirmed.json").exists()
    assert not (run_dir / "pages.json").exists()
    assert not (run_dir / "report.md").exists()

    harness.services.fetcher_factory = working_fetcher
    result = harness.run(run_dir, resume=True)

    assert result.reused == ["extraction.json", "places.json", "places.confirmed.json"]
    assert harness.llm.calls.count("ExtractedClaims") == 1
    assert result.report_path.exists()


def test_single_claim_failures_do_not_stop_the_run(run_dir: Path) -> None:
    llm = ScriptedLLM(
        fail={
            "Todos os dias": LLMError("evidence failed"),  # claim-3: evidence extraction fails
            "claim-5": LLMAPIError("verification failed", status_code=503),
        }
    )
    harness = Harness(llm=llm)

    result = harness.run(run_dir)

    statuses = [(c.claim_id, c.status, c.reason) for c in result.verification.claims]
    assert statuses == [
        ("claim-1", "completed", None),
        ("claim-2", "completed", None),
        ("claim-3", "not_verified", "evidence_extraction_failed"),
        ("claim-4", "completed", "no_evidence_found"),
        ("claim-5", "failed", "llm_error"),
    ]
    report = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "| Not Verified | 1 |" in report
    assert "| Verification Failed | 1 |" in report
    assert "verification failed" not in report  # the raw error stays in the JSON


# --- Resume ---------------------------------------------------------------------


def test_resume_reuses_every_step_and_rewrites_the_report(run_dir: Path) -> None:
    Harness().run(run_dir)
    before = {name: (run_dir / name).read_bytes() for name in STAGE_FILES}
    harness = Harness(answers=[])

    result = harness.run(run_dir, resume=True)

    assert result.reused == STAGE_FILES
    assert harness.llm.calls == []
    assert harness.search.calls == []
    assert harness.sites.requests == []
    assert {name: (run_dir / name).read_bytes() for name in STAGE_FILES} == before
    assert [line for line in harness.lines if line.startswith("      reused")] == [
        f"      reused {name}" for name in STAGE_FILES
    ]
    assert (run_dir / "report.md").exists()


def test_missing_stage_file_is_computed_again_with_later_steps(run_dir: Path) -> None:
    Harness().run(run_dir)
    (run_dir / "evidence.json").unlink()
    harness = Harness(answers=[])

    result = harness.run(run_dir, resume=True)

    assert result.reused == STAGE_FILES[:4]
    assert harness.llm.calls == []  # evidence and verdicts come from the LLM caches
    evidence = load(run_dir / "evidence.json", EvidenceFile)
    assert load(run_dir / "verification.json", VerificationFile).evidence == evidence


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"destination": "Lisbon, Portugal"}, "made for destination 'Porto, Portugal'"),
        ({"guide": "other"}, "the guide differs"),
    ],
)
def test_resume_refuses_changed_inputs(
    change: dict[str, str], message: str, run_dir: Path, tmp_path: Path
) -> None:
    Harness().run(run_dir)
    before = {p.name: p.read_bytes() for p in run_dir.iterdir()}
    kwargs: dict[str, Any] = dict(change)
    if "guide" in kwargs:
        other = tmp_path / "porto_guide.txt"
        other.write_text(GUIDE.read_text(encoding="utf-8") + "\nOne more line.\n", "utf-8")
        kwargs["guide"] = other
    harness = Harness(answers=[])

    with pytest.raises(RunError, match=message):
        harness.run(run_dir, resume=True, **kwargs)

    assert {p.name: p.read_bytes() for p in run_dir.iterdir()} == before
    assert harness.llm.calls == []


EXTRA_ISSUE = {"place_name": "x", "claim_id": "claim-1", "reason": "duplicate"}


def corrupt(run_dir: Path, name: str, edit: Any) -> None:
    path = run_dir / name
    if callable(edit):
        data = json.loads(path.read_text(encoding="utf-8"))
        edit(data)
        path.write_text(json.dumps(data), encoding="utf-8")
    else:
        path.write_text(edit, encoding="utf-8")


def _set(path: list[Any], value: Any) -> Any:
    def edit(data: Any) -> None:
        for key in path[:-1]:
            data = data[key]
        data[path[-1]] = value

    return edit


@pytest.mark.parametrize(
    ("name", "edit", "message"),
    [
        ("evidence.json", "{broken", "evidence.json is not a valid EvidenceFile"),
        ("run.json", "{}", "run.json is not a valid RunManifest"),
        ("guide.txt", "changed", "guide.txt is missing or was changed"),
        (
            "extraction.json",
            _set(["claims", 0, "original_excerpt"], "Entry is free"),
            "excerpt is not in the guide",
        ),
        (
            "places.json",
            _set(["destination"], "Lisbon, Portugal"),
            "made for destination 'Lisbon, Portugal'",
        ),
        (
            "places.confirmed.json",
            _set(["resolutions", 1, "candidates"], []),
            "changes the automatically resolved place 'Torre dos Clérigos'",
        ),
        (
            "places.confirmed.json",
            _set(["resolutions", 2, "confirmation"], None),
            "is not a valid PlaceResolutionFile",
        ),
        (
            "pages.json",
            _set(["pages", 0, "title"], "Edited"),
            "evidence.json was not made from the current pages.json",
        ),
        (
            "evidence.json",
            _set(["prompt_version"], "evidence-v0"),
            "made with prompt 'evidence-v0'",
        ),
        (
            "verification.json",
            _set(["evidence", "issues"], [EXTRA_ISSUE]),
            "was not made from the current evidence.json",
        ),
    ],
)  # fmt: skip
def test_resume_refuses_corrupt_or_inconsistent_files(
    name: str, edit: Any, message: str, run_dir: Path
) -> None:
    Harness().run(run_dir)
    corrupt(run_dir, name, edit)
    harness = Harness(answers=[])

    with pytest.raises(RunError, match=message):
        harness.run(run_dir, resume=True)

    assert harness.llm.calls == []
    assert harness.sites.requests == []


def test_manually_changed_unresolved_place_is_refused(run_dir: Path) -> None:
    Harness().run(run_dir)

    def promote(data: Any) -> None:
        # Mark Majestic as resolved automatically, as if no person had confirmed it.
        majestic = data["resolutions"][2]
        majestic["reason"] = "unique_match"
        majestic["confirmation"] = None

    corrupt(run_dir, "places.confirmed.json", promote)

    with pytest.raises(RunError, match="changes 'Majestic Café' without a manual confirmation"):
        Harness(answers=[]).run(run_dir, resume=True)


# --- Resume: LLM model checks ---------------------------------------------------


def test_run_json_records_the_extraction_llm(run_dir: Path) -> None:
    Harness().run(run_dir)

    assert load(run_dir / "run.json", RunManifest).extraction_llm == SCRIPTED_LLM


def test_run_json_has_no_llm_when_extraction_failed(run_dir: Path) -> None:
    harness = Harness(llm=ScriptedLLM(fail={"extraction": LLMError("down")}))

    with pytest.raises(StageError):
        harness.run(run_dir)

    assert load(run_dir / "run.json", RunManifest).extraction_llm is None


def test_changed_model_is_refused_for_the_first_llm_step(run_dir: Path) -> None:
    Harness().run(run_dir)
    before = {p.name: p.read_bytes() for p in run_dir.iterdir()}
    harness = Harness(answers=[])
    harness.configured = LLMIdentity(provider="fake", model="other")

    with pytest.raises(RunError) as excinfo:
        harness.run(run_dir, resume=True)

    assert str(excinfo.value).startswith(
        f"Cannot resume: {run_dir / 'extraction.json'} was made with the LLM fake/scripted, "
        "but the configured LLM is fake/other (ROAMLY_LLM_PROVIDER / ROAMLY_LLM_MODEL)."
    )
    assert {p.name: p.read_bytes() for p in run_dir.iterdir()} == before
    assert harness.llm.calls == []


@pytest.mark.parametrize("name", ["evidence.json", "verification.json"])
def test_changed_model_is_refused_for_evidence_and_verification(name: str, run_dir: Path) -> None:
    # The file records another model than the configured one (e.g. an earlier resume
    # ran this step with ROAMLY_LLM_MODEL set differently).
    Harness().run(run_dir)
    corrupt(run_dir, name, _set(["model_settings", "model"], "other"))

    with pytest.raises(RunError, match=f"{name} was made with the LLM fake/other"):
        Harness(answers=[]).run(run_dir, resume=True)


def test_missing_llm_record_in_old_run_json_is_refused(run_dir: Path) -> None:
    Harness().run(run_dir)
    corrupt(run_dir, "run.json", _set(["extraction_llm"], None))

    with pytest.raises(RunError, match="does not record which LLM model made it"):
        Harness(answers=[]).run(run_dir, resume=True)


def test_old_run_resumes_after_extraction_is_computed_again(run_dir: Path) -> None:
    harness = Harness(interactive=False)
    with pytest.raises(ConfirmationRequired):
        harness.run(run_dir)
    # A run.json written before the LLM was recorded.
    corrupt(run_dir, "run.json", lambda data: data.pop("extraction_llm"))
    (run_dir / "extraction.json").unlink()
    (run_dir / "places.json").unlink()

    result = Harness().run(run_dir, resume=True)

    assert result.reused == []
    assert load(run_dir / "run.json", RunManifest).extraction_llm == SCRIPTED_LLM


def test_unchanged_model_needs_no_api_key(run_dir: Path) -> None:
    Harness().run(run_dir)
    harness = Harness(answers=[])

    def no_key() -> Any:
        raise CLIError("Environment variable ROAMLY_LLM_API_KEY is not set")

    harness.services.client_factory = no_key

    assert harness.run(run_dir, resume=True).reused == STAGE_FILES


def test_configured_llm_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ROAMLY_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("ROAMLY_LLM_MODEL", raising=False)
    monkeypatch.delenv("ROAMLY_LLM_API_KEY", raising=False)
    assert configured_llm_from_env() == LLMIdentity(provider="deepseek", model="deepseek-flash")

    monkeypatch.setenv("ROAMLY_LLM_MODEL", "deepseek-pro")
    assert configured_llm_from_env() == LLMIdentity(provider="deepseek", model="deepseek-pro")


def test_resume_needs_a_run_directory_made_by_roamly_run(run_dir: Path) -> None:
    with pytest.raises(RunError, match="run.json is missing"):
        Harness().run(run_dir, resume=True)


# --- Run directory protection and caches ----------------------------------------


def test_existing_run_directory_is_not_overwritten(run_dir: Path) -> None:
    Harness().run(run_dir)
    before = {p.name: p.read_bytes() for p in run_dir.iterdir()}
    harness = Harness()

    with pytest.raises(RunError, match="Run directory is not empty"):
        harness.run(run_dir)

    assert {p.name: p.read_bytes() for p in run_dir.iterdir()} == before
    assert harness.llm.calls == []


def test_empty_existing_run_directory_is_used(run_dir: Path) -> None:
    run_dir.mkdir(parents=True)

    assert Harness().run(run_dir).report_path.exists()


def test_second_run_reuses_the_caches(tmp_path: Path) -> None:
    Harness().run(tmp_path / "first")
    harness = Harness()

    harness.run(tmp_path / "second")

    assert harness.llm.calls == []
    assert harness.sites.requests == []
    assert (tmp_path / ".roamly_cache").is_dir()


def test_no_cache_calls_everything_again(tmp_path: Path) -> None:
    Harness().run(tmp_path / "first", use_cache=False)
    harness = Harness()

    harness.run(tmp_path / "second", use_cache=False)

    assert len(harness.llm.calls) == 8
    assert len(harness.sites.requests) == 3
    assert not (tmp_path / ".roamly_cache").exists()


def test_invalid_guide_and_destination(tmp_path: Path) -> None:
    with pytest.raises(RunError, match="File not found"):
        Harness().run(tmp_path / "run", guide=tmp_path / "missing.txt")
    with pytest.raises(RunError, match="A destination is required"):
        Harness().run(tmp_path / "run", destination="  ")
    assert not (tmp_path / "run").exists()


def test_default_run_dir() -> None:
    path = default_run_dir(Path("guides/My Porto guide!.txt"), NOW)

    assert path == Path(".roamly_runs/20261201-093000-My-Porto-guide")
