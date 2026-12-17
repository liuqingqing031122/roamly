import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_run_pipeline import (
    GUIDE,
    INFERENCE,
    LELLO,
    SCRIPTED_LLM,
    SEARCH_RESULTS,
    ScriptedLLM,
    Sites,
)

from roamly.cli import CLIError
from roamly.llm import LLMAPIError, StructuredResponse
from roamly.main import create_app
from roamly.places import FakePlaceSearch, PlaceSearchError
from roamly.report import display_label, summarize
from roamly.run_pipeline import Services
from roamly.verification_cli import VerificationFile
from roamly.web.runs import SerializedSearch, WebRuns, check_environment, website_url
from roamly.web.schemas import MAX_GUIDE_CHARS

DESTINATION = "Porto, Portugal"
GUIDE_TEXT = GUIDE.read_text(encoding="utf-8")
SECRET = "sk-test-secret-key"

# Places of the fake search: 0 Lello (no candidates), 1 Torre (resolved automatically),
# 2 Majestic (two same-name candidates).
CHOOSE_ALL = [
    {"index": 0, "action": "choose", "provider_id": "node/1", "search_name": "Livraria Lello"},
    {"index": 2, "action": "choose", "provider_id": "node/3"},
]


def run_inline(task: Callable[[], None]) -> None:
    task()


class Backend:
    """A web API with fake LLM, places, and websites; phases run inline by default."""

    def __init__(
        self,
        root: Path,
        *,
        llm: ScriptedLLM | None = None,
        start_task: Callable[[Callable[[], None]], None] = run_inline,
        search_limit: int = 20,
        preflight: Callable[[], str | None] = lambda: None,
    ) -> None:
        self.llm = llm or ScriptedLLM()
        self.fake_search = FakePlaceSearch(results=dict(SEARCH_RESULTS))
        self.sites = Sites()
        self.services = Services(
            client_factory=lambda: self.llm,  # type: ignore[arg-type, return-value]
            search_factory=lambda cache_dir: self.shared_search,
            fetcher_factory=self.sites,
            interactive=False,
            configured_llm=lambda: SCRIPTED_LLM,
        )
        self.shared_search = SerializedSearch(lambda: self.fake_search)
        self.runs = WebRuns(
            root,
            self.services,
            preflight=preflight,
            start_task=start_task,
            search_limit=search_limit,
        )
        app = create_app(self.runs, allowed_hosts=["127.0.0.1"])
        self.client = TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False)

    def create(self, guide_text: str = GUIDE_TEXT, destination: str = DESTINATION) -> str:
        response = self.client.post(
            "/api/runs", json={"guide_text": guide_text, "destination": destination}
        )
        assert response.status_code == 202, response.text
        return str(response.json()["run_id"])

    def status(self, run_id: str) -> dict[str, Any]:
        response = self.client.get(f"/api/runs/{run_id}")
        assert response.status_code == 200, response.text
        return dict(response.json())

    def search(self, run_id: str, index: int, name: str) -> Any:
        return self.client.post(f"/api/runs/{run_id}/places/{index}/search", json={"name": name})

    def confirm(self, run_id: str, decisions: list[dict[str, Any]]) -> Any:
        return self.client.put(f"/api/runs/{run_id}/confirmation", json={"decisions": decisions})

    def complete(self, run_id: str) -> None:
        assert self.search(run_id, 0, "Livraria Lello").status_code == 200
        assert self.confirm(run_id, CHOOSE_ALL).status_code == 200
        assert self.client.post(f"/api/runs/{run_id}/verify").status_code == 202


@pytest.fixture(autouse=True)
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The pipeline caches use relative paths; keep them inside the test directory."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / ".roamly_runs" / "web"


@pytest.fixture
def backend(root: Path) -> Backend:
    return Backend(root)


def error_of(response: Any) -> tuple[int, str]:
    body = response.json()
    assert set(body) == {"error"} and set(body["error"]) == {"code", "message"}
    return response.status_code, body["error"]["code"]


# --- Full workflow --------------------------------------------------------------


def test_full_workflow(backend: Backend, root: Path) -> None:
    client = backend.client
    run_id = backend.create()
    run_dir = root / run_id

    status = backend.status(run_id)
    assert status["status"] == "needs_confirmation"
    assert status["destination"] == DESTINATION
    assert status["step"] == 2 and status["step_title"] == "Resolving places"
    assert status["summary"] is None
    assert sorted(p.name for p in run_dir.iterdir()) == [
        "extraction.json",
        "guide.txt",
        "places.json",
        "run.json",
        "web.json",
    ]

    places = client.get(f"/api/runs/{run_id}/places").json()
    assert places["editable"] is True
    assert [(p["place_name"], p["needs_confirmation"], p["hint"]) for p in places["places"]] == [
        ("Lello Bookshop", True, "no_candidates"),
        ("Torre dos Clérigos", False, None),
        ("Majestic Café", True, None),
    ]
    assert places["places"][2]["candidates"][0] == {
        "provider_id": "node/3",
        "name": "Majestic Café",
        "display_name": "Majestic Café, Porto, Portugal",
        "category": None,
        "area": "inside",
        "website": "https://cafe.example/",
        "website_url": "https://cafe.example/",
    }

    search = backend.search(run_id, 0, "Livraria Lello").json()
    assert search["repeated"] is False
    assert search["hint"] is None
    assert [c["provider_id"] for c in search["candidates"]] == ["node/1"]
    assert search["searches_used"] == 1

    confirmed = backend.confirm(run_id, CHOOSE_ALL)
    assert confirmed.status_code == 200
    assert confirmed.json()["status"] == "ready_to_verify"
    assert [p["decision"] for p in confirmed.json()["places"]] == ["chosen", None, "chosen"]
    assert backend.status(run_id)["status"] == "ready_to_verify"

    verify = client.post(f"/api/runs/{run_id}/verify")
    assert verify.status_code == 202
    status = backend.status(run_id)
    assert status["status"] == "completed"
    assert status["step"] == 7
    assert status["summary"] == {
        "total": 5,
        "supported": 3,
        "contradicted": 0,
        "unable_to_verify": 2,
        "not_verified": 0,
        "verification_failed": 0,
        "completed_checks": 5,
    }

    results = client.get(f"/api/runs/{run_id}/results").json()
    verification = VerificationFile.model_validate_json(
        (run_dir / "verification.json").read_text(encoding="utf-8")
    )
    assert results["guide_text"] == GUIDE_TEXT
    assert [c["claim_id"] for c in results["claims"]] == [f"claim-{n}" for n in range(1, 6)]
    assert [c["label"] for c in results["claims"]] == [
        display_label(v) for v in verification.claims
    ]
    assert results["summary"]["supported"] == summarize(verification).supported
    assert results["claims"][4]["explanation"] == INFERENCE
    assert "".join(s["text"] for s in results["segments"]) == GUIDE_TEXT

    report = client.get(f"/api/runs/{run_id}/report.md")
    assert report.status_code == 200
    assert report.headers["content-type"].startswith("text/markdown")
    assert report.text == (run_dir / "report.md").read_text(encoding="utf-8")


def test_phase_b_reuses_phase_a(backend: Backend, root: Path) -> None:
    run_id = backend.create()
    calls_after_a = list(backend.llm.calls)

    backend.complete(run_id)

    assert calls_after_a == ["ExtractedClaims"]
    assert backend.llm.calls.count("ExtractedClaims") == 1  # extraction.json was reused
    assert backend.fake_search.calls.count(("Lello Bookshop", DESTINATION)) == 1
    run_dir = root / run_id
    assert (run_dir / "places.confirmed.json").exists()
    assert (run_dir / "report.md").exists()


def test_run_without_places_to_confirm_is_ready_to_verify(root: Path) -> None:
    backend = Backend(root)
    backend.fake_search.results.update(
        {
            "Lello Bookshop": [LELLO.model_copy(update={"name": "Lello Bookshop"})],
            "Majestic Café": SEARCH_RESULTS["Majestic Café"][:1],
        }
    )
    run_id = backend.create()

    assert backend.status(run_id)["status"] == "ready_to_verify"
    assert backend.client.get(f"/api/runs/{run_id}/places").json()["editable"] is False
    assert error_of(backend.confirm(run_id, [])) == (409, "not_confirming")
    assert backend.client.post(f"/api/runs/{run_id}/verify").status_code == 202
    assert backend.status(run_id)["status"] == "completed"


# --- Background tasks and polling -----------------------------------------------


class GatedLLM(ScriptedLLM):
    """Waits for `gate` before answering, so a phase can be observed while running."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = threading.Event()

    def complete_structured(self, **kwargs: Any) -> StructuredResponse[Any]:
        assert self.gate.wait(5)
        return super().complete_structured(**kwargs)


def poll(backend: Backend, run_id: str, until: set[str]) -> dict[str, Any]:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        status = backend.status(run_id)
        if status["status"] in until:
            return status
        time.sleep(0.01)
    raise AssertionError(f"run did not reach {until}")


def test_background_phase_and_polling(root: Path) -> None:
    from roamly.web.runs import start_thread

    llm = GatedLLM()
    backend = Backend(root, llm=llm, start_task=start_thread)

    run_id = backend.create()  # returns while extraction waits

    status = backend.status(run_id)
    assert status["status"] == "preparing"
    assert status["step"] == 1
    assert status["message"] == "Extracting claims…"
    assert error_of(backend.client.get(f"/api/runs/{run_id}/places")) == (409, "not_ready")
    assert error_of(backend.client.post(f"/api/runs/{run_id}/retry")) == (409, "run_busy")
    llm.gate.set()
    assert poll(backend, run_id, {"needs_confirmation"})["step"] == 2


def test_concurrent_modification_is_refused(root: Path) -> None:
    from roamly.web.runs import start_thread

    llm = GatedLLM()
    llm.gate.set()
    backend = Backend(root, llm=llm, start_task=start_thread)
    run_id = backend.create()
    poll(backend, run_id, {"needs_confirmation"})
    assert backend.search(run_id, 0, "Livraria Lello").status_code == 200
    assert backend.confirm(run_id, CHOOSE_ALL).status_code == 200
    llm.gate.clear()

    assert backend.client.post(f"/api/runs/{run_id}/verify").status_code == 202
    assert backend.status(run_id)["status"] == "verifying"
    assert error_of(backend.client.post(f"/api/runs/{run_id}/verify")) == (409, "run_busy")
    assert error_of(backend.confirm(run_id, CHOOSE_ALL)) == (409, "run_busy")
    assert error_of(backend.search(run_id, 0, "Lello")) == (409, "run_busy")
    llm.gate.set()
    assert poll(backend, run_id, {"completed"})["summary"]["total"] == 5


def test_two_searches_at_once_on_one_run(backend: Backend) -> None:
    run_id = backend.create()
    entered, release = threading.Event(), threading.Event()
    original = backend.fake_search.search

    def slow_search(name: str, *, destination: str | None) -> Any:
        entered.set()
        assert release.wait(5)
        return original(name, destination=destination)

    backend.fake_search.search = slow_search  # type: ignore[method-assign]
    first: list[Any] = []
    thread = threading.Thread(target=lambda: first.append(backend.search(run_id, 0, "Lello")))
    thread.start()
    assert entered.wait(5)

    assert error_of(backend.search(run_id, 2, "Majestic")) == (409, "run_busy")
    release.set()
    thread.join(5)
    assert first[0].status_code == 200


def test_shared_search_serializes_all_requests() -> None:
    active, overlaps = 0, 0
    guard = threading.Lock()

    class Probe:
        def search(self, name: str, *, destination: str | None) -> list[Any]:
            nonlocal active, overlaps
            with guard:
                active += 1
                overlaps = max(overlaps, active)
            time.sleep(0.01)
            with guard:
                active -= 1
            return []

    shared = SerializedSearch(Probe)
    threads = [
        threading.Thread(target=lambda: shared.search("x", destination=None)) for _ in range(5)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)

    assert overlaps == 1


# --- Restart, failures, and resume ----------------------------------------------


def test_restart_shows_interrupted_and_retry_resumes(root: Path) -> None:
    never_started = Backend(root, start_task=lambda task: None)
    run_id = never_started.create()
    assert never_started.status(run_id)["status"] == "preparing"

    restarted = Backend(root)  # a new process: the phase is gone

    assert restarted.status(run_id)["status"] == "interrupted"
    assert restarted.client.post(f"/api/runs/{run_id}/retry").status_code == 202
    assert restarted.status(run_id)["status"] == "needs_confirmation"


def test_interrupted_verify_phase_can_be_verified_again(root: Path) -> None:
    backend = Backend(root)
    run_id = backend.create()
    backend.search(run_id, 0, "Livraria Lello")
    backend.confirm(run_id, CHOOSE_ALL)
    backend.runs.start_task = lambda task: None
    backend.client.post(f"/api/runs/{run_id}/verify")

    restarted = Backend(root)
    assert restarted.status(run_id)["status"] == "interrupted"
    assert restarted.client.post(f"/api/runs/{run_id}/verify").status_code == 202
    assert restarted.status(run_id)["status"] == "completed"


def test_failed_prepare_shows_a_safe_error_and_retry_resumes(root: Path) -> None:
    detail = f"provider says: invalid key {SECRET} at /internal/path"
    failing = ScriptedLLM(fail={"extraction": LLMAPIError(detail, status_code=401)})
    backend = Backend(root, llm=failing)

    run_id = backend.create()

    status = backend.status(run_id)
    assert status["status"] == "failed"
    assert status["phase"] == "prepare"
    assert status["error"] == (
        "Step 1/7 (extracting claims) failed: the LLM call failed: LLMAPIError (HTTP 401)"
    )
    raw = backend.client.get(f"/api/runs/{run_id}").text
    assert SECRET not in raw and "/internal/path" not in raw
    assert error_of(backend.client.post(f"/api/runs/{run_id}/verify")) == (409, "not_ready")

    backend.llm.fail.clear()
    assert backend.client.post(f"/api/runs/{run_id}/retry").status_code == 202
    assert backend.status(run_id)["status"] == "needs_confirmation"
    assert backend.status(run_id)["error"] is None


def test_failed_verify_keeps_files_and_can_be_retried(backend: Backend, root: Path) -> None:
    run_id = backend.create()
    backend.search(run_id, 0, "Livraria Lello")
    backend.confirm(run_id, CHOOSE_ALL)
    working = backend.services.fetcher_factory

    def broken(cache_dir: Path | None, refresh: bool) -> Any:
        raise CLIError("ROAMLY_FETCH_USER_AGENT: A User-Agent is required")

    backend.services.fetcher_factory = broken
    backend.client.post(f"/api/runs/{run_id}/verify")

    status = backend.status(run_id)
    assert status["status"] == "failed"
    assert status["phase"] == "verify"
    assert "Step 4/7" in status["error"]
    assert (root / run_id / "places.confirmed.json").exists()
    assert error_of(backend.client.get(f"/api/runs/{run_id}/results")) == (409, "not_completed")

    backend.services.fetcher_factory = working
    assert backend.client.post(f"/api/runs/{run_id}/verify").status_code == 202
    assert backend.status(run_id)["status"] == "completed"


def test_paths_are_removed_from_pipeline_errors(backend: Backend, root: Path) -> None:
    run_id = backend.create()
    backend.search(run_id, 0, "Livraria Lello")
    backend.confirm(run_id, CHOOSE_ALL)
    # Phase B resumes with a damaged places.json and refuses it.
    (root / run_id / "places.json").write_text("{broken", encoding="utf-8")
    backend.client.post(f"/api/runs/{run_id}/verify")

    error = backend.status(run_id)["error"]
    assert "places.json is not a valid PlaceResolutionFile" in error
    assert str(root) not in error


def test_unexpected_error_in_a_phase_is_generic(backend: Backend) -> None:
    def explode() -> Any:
        raise RuntimeError(f"boom {SECRET}")

    backend.services.client_factory = explode
    run_id = backend.create()

    status = backend.status(run_id)
    assert status["status"] == "failed"
    assert status["error"] == "An unexpected error occurred. Try again, or start a new run."


def test_single_claim_failures_still_complete(root: Path) -> None:
    llm = ScriptedLLM(fail={"claim-5": LLMAPIError(f"raw {SECRET}", status_code=503)})
    backend = Backend(root, llm=llm)
    run_id = backend.create()

    backend.complete(run_id)

    assert backend.status(run_id)["summary"]["verification_failed"] == 1
    results = backend.client.get(f"/api/runs/{run_id}/results")
    claim5 = results.json()["claims"][4]
    assert claim5["label"] == "Verification Failed"
    assert claim5["explanation"] is None
    assert claim5["reason_text"].startswith("The automated check could not be completed")
    assert SECRET not in results.text
    assert "rejected_output" not in results.text
    assert "LLM call failed" not in results.text


# --- Place confirmation ---------------------------------------------------------


def test_skip_leaves_places_unverified(backend: Backend) -> None:
    run_id = backend.create()
    decisions = [{"index": 0, "action": "skip"}, {"index": 2, "action": "skip"}]

    response = backend.confirm(run_id, decisions)
    backend.client.post(f"/api/runs/{run_id}/verify")

    assert [p["decision"] for p in response.json()["places"]] == ["skipped", None, "skipped"]
    assert backend.status(run_id)["summary"]["not_verified"] == 4
    assert backend.sites.requests == ["https://torre.example/"]


@pytest.mark.parametrize(
    ("decisions", "code"),
    [
        ([CHOOSE_ALL[1]], "incomplete_confirmation"),
        ([*CHOOSE_ALL, {"index": 2, "action": "skip"}], "duplicate_decision"),
        ([*CHOOSE_ALL, {"index": 1, "action": "skip"}], "place_already_resolved"),
        ([*CHOOSE_ALL, {"index": 7, "action": "skip"}], "unknown_place"),
        (
            [{"index": 0, "action": "choose", "provider_id": "node/1"}, CHOOSE_ALL[1]],
            "unknown_candidate",  # node/1 came from a search, not from the original list
        ),
        (
            [CHOOSE_ALL[0], {"index": 2, "action": "choose", "provider_id": "node/999"}],
            "unknown_candidate",
        ),
        (
            [
                {"index": 0, "action": "choose", "provider_id": "node/1", "search_name": "Lello"},
                CHOOSE_ALL[1],
            ],
            "unknown_search",
        ),
        (
            [
                CHOOSE_ALL[0],
                {**CHOOSE_ALL[0], "index": 2},
            ],
            "unknown_search",  # that search belongs to place 0
        ),
    ],
    ids=[
        "incomplete",
        "duplicate",
        "auto_resolved_place",
        "unknown_index",
        "candidate_from_elsewhere",
        "forged_provider_id",
        "search_never_made",
        "search_of_another_place",
    ],
)  # fmt: skip
def test_invalid_confirmations_write_nothing(
    decisions: list[dict[str, Any]], code: str, backend: Backend, root: Path
) -> None:
    run_id = backend.create()
    backend.search(run_id, 0, "Livraria Lello")

    assert error_of(backend.confirm(run_id, decisions)) == (422, code)
    assert not (root / run_id / "places.confirmed.json").exists()
    assert backend.status(run_id)["status"] == "needs_confirmation"


@pytest.mark.parametrize(
    "decision",
    [
        {"index": 2, "action": "choose", "provider_id": "node/3", "website": "http://10.0.0.1/"},
        {"index": 2, "action": "choose", "candidate": {"provider_id": "x", "website": "http://x"}},
        {"index": 2, "action": "choose"},
        {"index": 2, "action": "skip", "provider_id": "node/3"},
        {"index": -1, "action": "skip"},
        {"index": 2, "action": "maybe"},
    ],
    ids=["website", "candidate_object", "no_provider_id", "skip_with_id", "negative", "action"],
)
def test_malformed_decisions_are_refused(
    decision: dict[str, Any], backend: Backend, root: Path
) -> None:
    run_id = backend.create()

    response = backend.confirm(run_id, [{"index": 0, "action": "skip"}, decision])

    assert error_of(response) == (422, "invalid_request")
    assert "10.0.0.1" not in response.text  # submitted values are not echoed
    assert not (root / run_id / "places.confirmed.json").exists()


def test_confirmation_uses_the_saved_search_without_searching_again(backend: Backend) -> None:
    run_id = backend.create()
    backend.search(run_id, 0, "Livraria Lello")
    calls = len(backend.fake_search.calls)
    # The search would now return nothing: only the saved snapshot can confirm node/1.
    backend.fake_search.results["Livraria Lello"] = []

    assert backend.confirm(run_id, CHOOSE_ALL).status_code == 200
    assert len(backend.fake_search.calls) == calls


def test_the_latest_search_under_a_name_is_used(backend: Backend) -> None:
    run_id = backend.create()
    backend.search(run_id, 0, "Livraria Lello")
    backend.fake_search.results["Livraria Lello"] = []
    backend.search(run_id, 0, "Livraria Lello")

    assert error_of(backend.confirm(run_id, CHOOSE_ALL)) == (422, "unknown_candidate")


def test_confirming_twice_is_refused(backend: Backend) -> None:
    run_id = backend.create()
    backend.search(run_id, 0, "Livraria Lello")
    assert backend.confirm(run_id, CHOOSE_ALL).status_code == 200

    assert error_of(backend.confirm(run_id, CHOOSE_ALL)) == (409, "already_confirmed")


def test_confirmed_file_passes_the_pipeline_checks(backend: Backend, root: Path) -> None:
    from roamly.places_cli import PlaceResolutionFile
    from roamly.run_pipeline import check_confirmation

    run_id = backend.create()
    backend.search(run_id, 0, "Livraria Lello")
    backend.confirm(run_id, CHOOSE_ALL)

    run_dir = root / run_id
    places = PlaceResolutionFile.model_validate_json((run_dir / "places.json").read_text("utf-8"))
    confirmed = PlaceResolutionFile.model_validate_json(
        (run_dir / "places.confirmed.json").read_text("utf-8")
    )
    assert check_confirmation(places, confirmed) is None
    lello = confirmed.resolutions[0]
    assert lello.reason == "manually_confirmed"
    assert lello.confirmation is not None and lello.confirmation.search_name == "Livraria Lello"
    assert lello.place is not None and lello.place.website == "https://lello.example/"


# --- Search ---------------------------------------------------------------------


def test_repeated_search_is_pointed_out(backend: Backend) -> None:
    run_id = backend.create()

    first = backend.search(run_id, 0, "  the LELLO bookshop ").json()  # the automatic search
    backend.search(run_id, 2, "Café Majestic")
    again = backend.search(run_id, 2, "café majestic").json()
    fresh = backend.search(run_id, 0, "Livraria Lello").json()

    assert first["repeated"] is True and first["hint"] == "no_candidates"
    assert again["repeated"] is True
    assert fresh["repeated"] is False
    assert backend.fake_search.calls[-1] == ("Livraria Lello", DESTINATION)


WEBSITES = [
    ("https://www.livrarialello.pt/", "https://www.livrarialello.pt/"),
    ("http://cafe.example/menu?lang=pt", "http://cafe.example/menu?lang=pt"),
    ("https://cafe.example/a(b)", "https://cafe.example/a%28b%29"),
    ("www.cafemajestic.com", None),  # no scheme
    ("cafemajestic.com/pt", None),
    ("javascript:alert(1)", None),
    ("data:text/html,<b>x</b>", None),
    ("ftp://cafe.example/", None),
    ("https://", None),
    ("https://cafe example/", None),
    ("http://localhost:8000/", None),
    ("http://api.localhost/", None),
    ("http://127.0.0.1/", None),
    ("http://10.0.0.5/admin", None),
    ("http://192.168.1.1/", None),
    ("http://169.254.169.254/latest/meta-data/", None),
    ("http://[::1]/", None),
    ("http://[::ffff:10.0.0.1]/", None),
    ("https://user:pass@cafe.example/", None),
    ("http://93.184.216.34/", "http://93.184.216.34/"),
    (None, None),
    ("", None),
]


@pytest.mark.parametrize(("website", "expected"), WEBSITES)
def test_website_url(website: str | None, expected: str | None) -> None:
    assert website_url(website) == expected


def test_candidates_carry_text_and_safe_link(backend: Backend) -> None:
    candidates = [
        LELLO.model_copy(update={"provider_id": f"node/{n}", "website": website})
        for n, (website, _) in enumerate(WEBSITES)
    ]
    backend.fake_search.results["Lello"] = candidates
    run_id = backend.create()

    found = backend.search(run_id, 0, "Lello").json()["candidates"]
    listed = backend.client.get(f"/api/runs/{run_id}/places").json()["places"][0]["searches"]

    assert [(c["website"], c["website_url"]) for c in found] == WEBSITES
    assert listed[0]["candidates"] == found
    # The confirmed place keeps the original website for fetching, unchanged.
    choice = {"index": 0, "action": "choose", "provider_id": "node/3", "search_name": "Lello"}
    assert backend.confirm(run_id, [choice, CHOOSE_ALL[1]]).status_code == 200


def test_search_history_is_returned_with_the_places(backend: Backend) -> None:
    run_id = backend.create()
    backend.search(run_id, 0, "Livraria Lello")

    lello = backend.client.get(f"/api/runs/{run_id}/places").json()["places"][0]

    assert [s["name"] for s in lello["searches"]] == ["Livraria Lello"]
    assert lello["searches"][0]["candidates"][0]["provider_id"] == "node/1"


def test_search_limit(root: Path) -> None:
    backend = Backend(root, search_limit=2)
    run_id = backend.create()
    backend.fake_search.results["Boom"] = PlaceSearchError("timeout")

    assert error_of(backend.search(run_id, 0, "Boom")) == (502, "search_failed")
    assert backend.search(run_id, 0, "Lello").status_code == 200
    assert error_of(backend.search(run_id, 0, "Livraria Lello")) == (429, "search_limit")
    assert backend.status(run_id)["searches_used"] == 2
    assert backend.fake_search.calls[-1][0] == "Lello"


@pytest.mark.parametrize(
    ("index", "status", "code"),
    [(1, 409, "place_already_resolved"), (3, 404, "place_not_found"), (-1, 404, "place_not_found")],
)
def test_search_only_for_places_to_confirm(
    index: int, status: int, code: str, backend: Backend
) -> None:
    run_id = backend.create()

    assert error_of(backend.search(run_id, index, "Lello")) == (status, code)
    assert backend.status(run_id)["searches_used"] == 0


def test_search_after_confirmation_is_refused(backend: Backend) -> None:
    run_id = backend.create()
    backend.search(run_id, 0, "Livraria Lello")
    backend.confirm(run_id, CHOOSE_ALL)

    assert error_of(backend.search(run_id, 0, "Lello")) == (409, "not_confirming")


# --- Input and run id safety ----------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "/api/runs/abc",
        "/api/runs/20261201-093000-ABCDEF",
        "/api/runs/20261201-093000-abcdef",  # valid form, no such run
        "/api/runs/..%2F..%2Fetc",
        "/api/runs/20261201-093000-abcdef%2F..",
        "/api/runs/%2E%2E/places",
    ],
)
def test_unknown_or_unsafe_run_ids(path: str, backend: Backend) -> None:
    response = backend.client.get(path)

    assert response.status_code == 404
    assert "error" in response.json()


def test_directory_without_web_state_is_not_a_run(backend: Backend, root: Path) -> None:
    (root / "20261201-093000-abcdef").mkdir(parents=True)

    assert error_of(backend.client.get("/api/runs/20261201-093000-abcdef")) == (
        404,
        "run_not_found",
    )


@pytest.mark.parametrize(
    "body",
    [
        {"guide_text": "", "destination": DESTINATION},
        {"guide_text": "   \n ", "destination": DESTINATION},
        {"guide_text": "x" * (MAX_GUIDE_CHARS + 1), "destination": DESTINATION},
        {"guide_text": "text\x00", "destination": DESTINATION},
        {"guide_text": "text", "destination": ""},
        {"guide_text": "text", "destination": "Porto\nPortugal"},
        {"guide_text": "text", "destination": "P" * 201},
        {"guide_text": "text", "destination": DESTINATION, "run_dir": "/tmp/x"},
        {"guide_text": "text"},
    ],
    ids=[
        "empty",
        "blank",
        "too_long",
        "control_character",
        "no_destination",
        "multi_line_destination",
        "long_destination",
        "unknown_field",
        "missing_field",
    ],
)
def test_create_validation(body: dict[str, Any], backend: Backend, root: Path) -> None:
    response = backend.client.post("/api/runs", json=body)

    assert error_of(response) == (422, "invalid_request")
    assert not root.exists()
    assert backend.llm.calls == []


def test_guide_at_the_limit_and_windows_line_endings(backend: Backend, root: Path) -> None:
    text = GUIDE_TEXT.replace("\n", "\r\n")

    run_id = backend.create(guide_text=text)

    assert (root / run_id / "guide.txt").read_bytes() == GUIDE_TEXT.encode("utf-8")
    assert backend.status(run_id)["status"] == "needs_confirmation"


@pytest.mark.parametrize("name", ["", "x" * 201, "Lello\nBookshop"])
def test_search_name_validation(name: str, backend: Backend) -> None:
    run_id = backend.create()

    assert error_of(backend.search(run_id, 0, name)) == (422, "invalid_request")
    assert backend.status(run_id)["searches_used"] == 0


def test_large_request_body_is_refused(backend: Backend) -> None:
    body = json.dumps({"guide_text": "x" * 300_000, "destination": DESTINATION})

    response = backend.client.post(
        "/api/runs", content=body, headers={"content-type": "application/json"}
    )

    assert error_of(response) == (413, "request_too_large")


def test_server_not_configured(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ROAMLY_LLM_API_KEY", raising=False)
    monkeypatch.setenv("ROAMLY_NOMINATIM_USER_AGENT", "test/1.0")
    backend = Backend(root, preflight=check_environment)

    response = backend.client.post(
        "/api/runs", json={"guide_text": GUIDE_TEXT, "destination": DESTINATION}
    )

    assert error_of(response) == (503, "not_configured")
    assert "ROAMLY_LLM_API_KEY is not set" in response.json()["error"]["message"]
    assert not root.exists()


def test_check_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROAMLY_LLM_API_KEY", SECRET)
    monkeypatch.setenv("ROAMLY_NOMINATIM_USER_AGENT", "test/1.0")
    assert check_environment() is None

    monkeypatch.setenv("ROAMLY_NOMINATIM_USER_AGENT", " ")
    message = check_environment()
    assert message is not None and "ROAMLY_NOMINATIM_USER_AGENT" in message
    assert SECRET not in message


def test_results_and_report_only_when_completed(backend: Backend) -> None:
    run_id = backend.create()

    assert error_of(backend.client.get(f"/api/runs/{run_id}/results")) == (409, "not_completed")
    assert error_of(backend.client.get(f"/api/runs/{run_id}/report.md")) == (409, "not_completed")


def test_report_file_alone_does_not_mean_completed(backend: Backend, root: Path) -> None:
    run_id = backend.create()
    (root / run_id / "report.md").write_text("# fake", encoding="utf-8")

    assert backend.status(run_id)["status"] == "needs_confirmation"
    assert error_of(backend.client.get(f"/api/runs/{run_id}/report.md")) == (409, "not_completed")


def test_unknown_routes_and_methods_use_the_error_format(backend: Backend) -> None:
    assert error_of(backend.client.get("/api/nothing")) == (404, "not_found")
    assert error_of(backend.client.delete("/api/runs")) == (405, "method_not_allowed")


def test_unexpected_server_error_is_generic(backend: Backend) -> None:
    def explode(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(f"boom {SECRET}")

    backend.runs.status = explode  # type: ignore[method-assign]

    response = backend.client.get("/api/runs/20261201-093000-abcdef")

    assert error_of(response) == (500, "internal_error")
    assert SECRET not in response.text


def test_saved_web_state_has_no_secrets(root: Path) -> None:
    llm = ScriptedLLM(fail={"extraction": LLMAPIError(f"key {SECRET}", status_code=401)})
    backend = Backend(root, llm=llm)
    run_id = backend.create()

    for path in (root / run_id).iterdir():
        assert SECRET not in path.read_text(encoding="utf-8")


def test_places_show_the_place_that_is_checked(backend: Backend) -> None:
    run_id = backend.create()

    def resolved() -> list[str | None]:
        places = backend.client.get(f"/api/runs/{run_id}/places").json()["places"]
        return [p["resolved_place"] and p["resolved_place"]["provider_id"] for p in places]

    # Automatic match at once; nothing for the places still to decide.
    assert resolved() == [None, "node/2", None]
    torre = backend.client.get(f"/api/runs/{run_id}/places").json()["places"][1]
    assert torre["resolved_place"]["website_url"] == "https://torre.example/"
    assert torre["selected_provider_id"] is None  # unchanged: only for a person's choice

    backend.search(run_id, 0, "Livraria Lello")
    decisions = [CHOOSE_ALL[0], {"index": 2, "action": "skip"}]
    assert backend.confirm(run_id, decisions).status_code == 200
    assert resolved() == ["node/1", "node/2", None]  # chosen, automatic, skipped
