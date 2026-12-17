"""Web runs: run directories, background phases, status, and place confirmation (M6.1).

A web run is an ordinary run directory under `.roamly_runs/web/<run_id>/`, made with
the same pipeline functions as `roamly-run`:

- Phase A (`prepare_places`): claims and places, then stop.
- Place confirmation: decisions from the browser become `places.confirmed.json`
  through `confirm_resolution` and `check_confirmation`.
- Phase B (`finish_run`): reuses steps 1-3 like `--resume` and runs the rest.

The directory also holds `web.json` (status, progress, safe error, manual searches),
which only this module reads. Phases run in a background thread; one process and one
worker are assumed. Each run has an in-process lock: an operation that changes a run
fails with 409 while another one, including a running phase, holds it.

Candidates are identified by reference only. A chosen `provider_id` must be among the
candidates the server itself saved for that place: the automatic lookup in
`places.json`, or a manual search recorded in `web.json`. Confirming never searches
again, and a client can never supply a website to fetch.
"""

import ipaddress
import logging
import os
import re
import secrets
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import AwareDatetime, BaseModel, Field, ValidationError

from roamly.cli import CLIError, create_client_from_env
from roamly.evaluation.predictions import write_json_file
from roamly.llm.deepseek import API_KEY_ENV
from roamly.places import (
    PlaceCandidate,
    PlaceResolution,
    PlaceSearch,
    PlaceSearchError,
    area_check,
    confirm_resolution,
    destination_parts,
    normalize_name,
)
from roamly.places_cli import PlaceResolutionFile, create_search_from_env
from roamly.places_confirm import initial_searched_names, match_hint
from roamly.places_nominatim import DEFAULT_CACHE_DIR as PLACES_CACHE_DIR
from roamly.places_nominatim import USER_AGENT_ENV as NOMINATIM_USER_AGENT_ENV
from roamly.report import safe_url
from roamly.run_pipeline import (
    CONFIRMED_FILE,
    DEFAULT_RUNS_DIR,
    GUIDE_FILE,
    MANIFEST_FILE,
    PLACES_FILE,
    REPORT_FILE,
    STEPS,
    VERIFICATION_FILE,
    RunError,
    RunManifest,
    Services,
    check_confirmation,
    create_run,
    finish_run,
    prepare_places,
    retrieval_mode_from_env,
    retrieval_settings,
)
from roamly.translation import DEFAULT_CACHE_DIR as TRANSLATION_CACHE_DIR
from roamly.translation import TranslationCache, TranslationResult, translate_texts
from roamly.verification_cli import VerificationFile
from roamly.web.results import build_results, summary_view
from roamly.web.schemas import (
    CandidateView,
    ConfirmationResponse,
    CreateRunResponse,
    Decision,
    PlacesResponse,
    PlaceView,
    ResultsResponse,
    RunPhase,
    RunStatus,
    RunStatusResponse,
    SearchResponse,
    SearchView,
    TranslationItemView,
    TranslationResponse,
)
from roamly.web_fetch_cli import create_fetcher

logger = logging.getLogger(__name__)

WEB_RUNS_DIR = DEFAULT_RUNS_DIR / "web"
STATE_FILE = "web.json"
GUIDE_NAME = "pasted-guide.txt"
SEARCH_LIMIT = 20
RUN_ID_PATTERN = re.compile(r"\A\d{8}-\d{6}-[0-9a-f]{6}\Z")
_PROGRESS = re.compile(r"\A\[(\d+)/\d+\] (.+?)\.\.\.\Z")
UNEXPECTED_ERROR = "An unexpected error occurred. Try again, or start a new run."

SavedStatus = Literal[
    "preparing", "needs_confirmation", "ready_to_verify", "verifying", "completed", "failed"
]


class ApiError(Exception):
    """An error shown to the client as {"error": {"code", "message"}}."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class SearchRecord(BaseModel):
    """The candidates of one manual search, saved so a choice can be checked later."""

    index: int
    name: str
    candidates: list[PlaceCandidate]
    searched_at: AwareDatetime


class WebState(BaseModel):
    """`web.json`: what the web layer knows beyond the pipeline files."""

    format_version: Literal[1] = 1
    status: SavedStatus
    phase: RunPhase
    step: int | None = None
    step_title: str | None = None
    message: str | None = None
    error: str | None = None  # always a safe, short message
    updated_at: AwareDatetime
    search_count: int = 0  # every manual search attempt, including failed ones
    searches: list[SearchRecord] = Field(default_factory=list)


class SerializedSearch:
    """One shared `PlaceSearch` for the whole process, used by one caller at a time.

    Every Nominatim request of the web API (automatic lookups and manual searches of
    all runs) goes through this lock and the single client behind it, so its
    one-second interval applies across runs, not per instance.
    """

    def __init__(self, factory: Callable[[], PlaceSearch]) -> None:
        self._factory = factory
        self._search: PlaceSearch | None = None
        self._lock = threading.Lock()

    def search(self, name: str, *, destination: str | None) -> list[PlaceCandidate]:
        with self._lock:
            if self._search is None:
                self._search = self._factory()
            return self._search.search(name, destination=destination)


class _LazyClient:
    """Creates the LLM client only when a translation needs a model call."""

    def __init__(self, factory: Callable[[], Any]) -> None:
        self._factory = factory
        self._client: Any = None

    def complete_structured(self, **kwargs: Any) -> Any:
        if self._client is None:
            self._client = self._factory()
        return self._client.complete_structured(**kwargs)


def check_environment() -> str | None:
    """The missing setting that a run needs, or None (values are never shown)."""
    for name in (API_KEY_ENV, NOMINATIM_USER_AGENT_ENV):
        if not os.environ.get(name, "").strip():
            return f"The server is not configured: {name} is not set."
    return None


def default_services() -> Services:
    search = SerializedSearch(lambda: create_search_from_env(PLACES_CACHE_DIR))
    return Services(
        client_factory=create_client_from_env,
        search_factory=lambda cache_dir: search,
        fetcher_factory=create_fetcher,
        interactive=False,
        # ROAMLY_RETRIEVAL: "multi-page" (default), "single-page", or "agent" (opt-in);
        # checked at startup.
        **retrieval_settings(retrieval_mode_from_env()),
    )


def start_thread(task: Callable[[], None]) -> None:
    threading.Thread(target=task, name="roamly-web-run", daemon=True).start()


class WebRuns:
    """The web API's operations on runs. One instance per process."""

    def __init__(
        self,
        root: Path = WEB_RUNS_DIR,
        services: Services | None = None,
        *,
        preflight: Callable[[], str | None] = check_environment,
        start_task: Callable[[Callable[[], None]], None] = start_thread,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        search_limit: int = SEARCH_LIMIT,
        translation_cache_dir: Path | None = TRANSLATION_CACHE_DIR,
    ) -> None:
        self.root = root
        self.translation_cache_dir = translation_cache_dir
        self.services = services or default_services()
        self.preflight = preflight
        self.start_task = start_task
        self.now = now
        self.search_limit = search_limit
        self._guard = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}
        self._active: set[str] = set()  # runs whose phase runs in this process
        # One translation per run and language at a time (a second request waits and
        # then reads the cache), and at most two model-calling translations overall.
        self._translation_locks: dict[tuple[str, str], threading.Lock] = {}
        self._translation_slots = threading.BoundedSemaphore(2)

    # --- Operations -------------------------------------------------------------

    def create(self, guide_text: str, destination: str) -> CreateRunResponse:
        if (problem := self.preflight()) is not None:
            raise ApiError(503, "not_configured", problem)
        now = self.now()
        run_id = f"{now.astimezone(UTC):%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
        run_dir = self.root / run_id
        lock = self._acquire(run_id)
        try:
            create_run(run_dir, guide_text, GUIDE_NAME, destination, now=now)
            self._save(run_dir, WebState(status="preparing", phase="prepare", updated_at=now))
        except (RunError, OSError) as exc:
            lock.release()
            logger.error("Could not create run %s: %s", run_id, exc)
            raise ApiError(500, "internal_error", "The run could not be created.") from exc
        self._launch(run_id, run_dir, lock, "prepare")
        return CreateRunResponse(run_id=run_id, status="preparing")

    def status(self, run_id: str) -> RunStatusResponse:
        run_dir, state, manifest = self._open(run_id)
        status = self._status(run_id, run_dir, state)
        summary = None
        if status == "completed":
            summary = summary_view(self._load(run_dir, VERIFICATION_FILE, VerificationFile))
        return RunStatusResponse(
            run_id=run_id,
            status=status,
            phase=state.phase,
            step=state.step,
            total_steps=len(STEPS),
            step_title=state.step_title,
            message=state.message,
            destination=manifest.destination,
            created_at=manifest.created_at,
            updated_at=state.updated_at,
            error=state.error if status in ("failed", "interrupted") else None,
            summary=summary,
            searches_used=state.search_count,
            search_limit=self.search_limit,
        )

    def places(self, run_id: str) -> PlacesResponse:
        run_dir, state, manifest = self._open(run_id)
        status = self._status(run_id, run_dir, state)
        places = self._places_file(run_dir, status)
        return PlacesResponse(
            run_id=run_id,
            destination=manifest.destination,
            editable=status == "needs_confirmation",
            places=self._place_views(run_dir, places, state),
            searches_used=state.search_count,
            search_limit=self.search_limit,
        )

    def search(self, run_id: str, index: int, name: str) -> SearchResponse:
        run_dir, _, manifest = self._open(run_id)
        with self._locked(run_id):
            state = self._state(run_dir)
            if self._status(run_id, run_dir, state) != "needs_confirmation":
                raise ApiError(409, "not_confirming", "This run is not waiting for confirmation.")
            places = self._places_file(run_dir, "needs_confirmation")
            resolution = self._pending_place(places, index)
            if state.search_count >= self.search_limit:
                raise ApiError(
                    429,
                    "search_limit",
                    f"This run has used all {self.search_limit} manual searches.",
                )
            known = initial_searched_names(resolution) | {
                normalize_name(r.name) for r in state.searches if r.index == index
            }
            repeated = normalize_name(name) in known
            state.search_count += 1
            state.updated_at = self.now()
            try:
                search = self.services.search_factory(PLACES_CACHE_DIR)
                candidates = search.search(name, destination=manifest.destination)
            except PlaceSearchError as exc:
                self._save(run_dir, state)
                logger.warning("Place search failed for run %s: %s", run_id, exc)
                raise ApiError(502, "search_failed", "The place search failed. Try again.") from exc
            except CLIError as exc:
                self._save(run_dir, state)
                raise ApiError(503, "not_configured", "Place search is not configured.") from exc
            state.searches.append(
                SearchRecord(index=index, name=name, candidates=candidates, searched_at=self.now())
            )
            self._save(run_dir, state)
        return SearchResponse(
            index=index,
            name=name,
            repeated=repeated,
            hint=match_hint(candidates, name),
            candidates=self._candidate_views(candidates, manifest.destination),
            searches_used=state.search_count,
            search_limit=self.search_limit,
        )

    def confirm(self, run_id: str, decisions: list[Decision]) -> ConfirmationResponse:
        run_dir, _, _ = self._open(run_id)
        with self._locked(run_id):
            state = self._state(run_dir)
            status = self._status(run_id, run_dir, state)
            if status != "needs_confirmation":
                if (run_dir / CONFIRMED_FILE).exists():
                    raise ApiError(409, "already_confirmed", "The places are already confirmed.")
                raise ApiError(409, "not_confirming", "This run is not waiting for confirmation.")
            places = self._places_file(run_dir, status)
            confirmed = self._apply(places, decisions, state)
            if (problem := check_confirmation(places, confirmed)) is not None:
                logger.error("Rejected confirmation for run %s: %s", run_id, problem)
                raise ApiError(422, "invalid_confirmation", "The confirmation is not consistent.")
            try:
                write_json_file(run_dir / CONFIRMED_FILE, confirmed.model_dump_json(indent=2))
            except FileExistsError as exc:
                raise ApiError(
                    409, "already_confirmed", "The places are already confirmed."
                ) from exc
            state.status = "ready_to_verify"
            state.message = "Places confirmed."
            state.updated_at = self.now()
            self._save(run_dir, state)
        return ConfirmationResponse(
            run_id=run_id,
            status="ready_to_verify",
            places=self._place_views(run_dir, places, state),
        )

    def verify(self, run_id: str) -> RunStatusResponse:
        run_dir, state, _ = self._open(run_id)
        lock = self._acquire(run_id)
        try:
            state = self._state(run_dir)
            status = self._status(run_id, run_dir, state)
            retry = status in ("failed", "interrupted") and state.phase == "verify"
            if status != "ready_to_verify" and not retry:
                raise ApiError(409, "not_ready", "This run is not ready to be verified.")
            self._begin(run_dir, state, "verify")
        except BaseException:
            lock.release()
            raise
        self._launch(run_id, run_dir, lock, "verify")
        return self.status(run_id)

    def retry(self, run_id: str) -> RunStatusResponse:
        run_dir, state, _ = self._open(run_id)
        lock = self._acquire(run_id)
        try:
            state = self._state(run_dir)
            if self._status(run_id, run_dir, state) not in ("failed", "interrupted"):
                raise ApiError(
                    409, "not_failed", "Only a failed or interrupted run can be retried."
                )
            phase = state.phase
            self._begin(run_dir, state, phase)
        except BaseException:
            lock.release()
            raise
        self._launch(run_id, run_dir, lock, phase)
        return self.status(run_id)

    def results(self, run_id: str) -> ResultsResponse:
        run_dir = self._completed(run_id)
        guide_text = self._read(run_dir, GUIDE_FILE)
        result = self._load(run_dir, VERIFICATION_FILE, VerificationFile)
        try:
            return build_results(run_id, guide_text, result)
        except KeyError as exc:
            raise ApiError(500, "run_corrupt", "The results of this run are inconsistent.") from exc

    def translate(self, run_id: str, language: str) -> TranslationResponse:
        """Translations of the shown explanations, reasons, and evidence, for reading.

        Presentation only: nothing of the run is changed. Explanations and reasons are
        written in English, so they are not sent for an English reader. A failed text
        is "unavailable"; only when every text needing a model call failed is the
        request an error (502).
        """
        results = self.results(run_id)
        items: dict[str, str] = {}
        known_english: list[str] = []
        for claim in results.claims:
            for kind, text in (("explanation", claim.explanation), ("reason", claim.reason_text)):
                if not text:
                    continue
                key = f"{claim.claim_id}/{kind}"
                if language == "en":
                    known_english.append(key)
                else:
                    items[key] = text
            for evidence in claim.evidence:
                items[f"{claim.claim_id}/evidence/{evidence.evidence_id}"] = evidence.excerpt

        with self._guard:
            lock = self._translation_locks.setdefault((run_id, language), threading.Lock())
        with lock, self._translation_slots:
            cache = (
                TranslationCache(
                    self.translation_cache_dir,
                    self.services.configured_llm().model_dump(mode="json"),
                )
                if self.translation_cache_dir is not None
                else None
            )
            try:
                client = _LazyClient(self.services.client_factory)
                run = translate_texts(client, items, language, cache)
            except CLIError as exc:
                raise ApiError(
                    503, "not_configured", "Translation is not configured on the server."
                ) from exc
        if (
            run.model_calls > 0
            and run.failed_calls == run.model_calls
            and not any(r.status != "unavailable" for r in run.results.values())
        ):
            raise ApiError(502, "translation_failed", "The translation failed. Try again.")
        same = TranslationResult("same_language", None)
        found = {**run.results, **dict.fromkeys(known_english, same)}
        return TranslationResponse(
            run_id=run_id,
            language=language,  # type: ignore[arg-type]
            items=[
                TranslationItemView(id=key, status=result.status, text=result.text)
                for key, result in found.items()
            ],
        )

    def report(self, run_id: str) -> str:
        return self._read(self._completed(run_id), REPORT_FILE)

    # --- Background phases ------------------------------------------------------

    def _begin(self, run_dir: Path, state: WebState, phase: RunPhase) -> None:
        state.status = "preparing" if phase == "prepare" else "verifying"
        state.phase = phase
        state.step = state.step_title = state.error = None
        state.message = "Starting…"
        state.updated_at = self.now()
        self._save(run_dir, state)

    def _launch(self, run_id: str, run_dir: Path, lock: threading.Lock, phase: RunPhase) -> None:
        """Run a phase in the background; the task releases the run's lock at the end."""
        with self._guard:
            self._active.add(run_id)

        def task() -> None:
            try:
                self._run_phase(run_id, run_dir, phase)
            finally:
                with self._guard:
                    self._active.discard(run_id)
                lock.release()

        try:
            self.start_task(task)
        except BaseException:
            with self._guard:
                self._active.discard(run_id)
            lock.release()
            raise

    def _run_phase(self, run_id: str, run_dir: Path, phase: RunPhase) -> None:
        def say(line: str) -> None:
            if match := _PROGRESS.match(line):
                state = self._state(run_dir)
                state.step, state.step_title = int(match.group(1)), match.group(2)
                state.message = f"{match.group(2)}…"
                state.updated_at = self.now()
                self._save(run_dir, state)

        try:
            if phase == "prepare":
                places = prepare_places(run_dir, self.services, say=say, now=self.now)
                pending = any(r.status != "resolved" for r in places.resolutions)
                status: SavedStatus = "needs_confirmation" if pending else "ready_to_verify"
                message = "Confirm the places." if pending else "Ready to verify."
            else:
                finish_run(run_dir, self.services, say=say, now=self.now)
                status, message = "completed", "Completed."
            error = None
        except RunError as exc:
            status, message, error = "failed", "Failed.", _safe_message(exc, run_dir)
        except Exception:
            logger.exception("Unexpected error in run %s", run_id)
            status, message, error = "failed", "Failed.", UNEXPECTED_ERROR
        state = self._state(run_dir)
        state.status, state.message, state.error = status, message, error
        state.updated_at = self.now()
        self._save(run_dir, state)

    # --- Places -----------------------------------------------------------------

    def _apply(
        self, places: PlaceResolutionFile, decisions: list[Decision], state: WebState
    ) -> PlaceResolutionFile:
        """All decisions checked together; the confirmed file only if every one is valid."""
        pending = [i for i, r in enumerate(places.resolutions) if r.status != "resolved"]
        seen: set[int] = set()
        resolutions = list(places.resolutions)
        for decision in decisions:
            index = decision.index
            if index in seen:
                raise ApiError(422, "duplicate_decision", f"Place {index} has several decisions.")
            seen.add(index)
            if index >= len(resolutions):
                raise ApiError(422, "unknown_place", f"There is no place {index}.")
            if index not in pending:
                raise ApiError(
                    422,
                    "place_already_resolved",
                    f"Place {index} was resolved automatically and cannot be changed.",
                )
            if decision.action == "skip":
                continue
            candidates = self._candidates_for(resolutions[index], index, decision, state)
            chosen = next((c for c in candidates if c.provider_id == decision.provider_id), None)
            if chosen is None:
                raise ApiError(
                    422,
                    "unknown_candidate",
                    f"Place {index}: the chosen candidate is not among its search results.",
                )
            resolutions[index] = confirm_resolution(
                resolutions[index],
                chosen,
                candidates=candidates,
                search_name=decision.search_name,
            )
        if missing := [i for i in pending if i not in seen]:
            names = ", ".join(places.resolutions[i].place_name for i in missing)
            raise ApiError(422, "incomplete_confirmation", f"Decide every place first: {names}.")
        result = places.model_copy(update={"resolutions": resolutions})
        try:
            return PlaceResolutionFile.model_validate(result.model_dump())
        except ValidationError as exc:
            raise ApiError(
                422, "invalid_confirmation", "The confirmation is not consistent."
            ) from exc

    def _candidates_for(
        self, resolution: PlaceResolution, index: int, decision: Decision, state: WebState
    ) -> list[PlaceCandidate]:
        if decision.search_name is None:
            return resolution.candidates
        records = [r for r in state.searches if r.index == index and r.name == decision.search_name]
        if not records:
            raise ApiError(
                422,
                "unknown_search",
                f"Place {index}: no search for {decision.search_name!r} was made in this run.",
            )
        return records[-1].candidates

    def _pending_place(self, places: PlaceResolutionFile, index: int) -> PlaceResolution:
        if index >= len(places.resolutions):
            raise ApiError(404, "place_not_found", f"There is no place {index}.")
        resolution = places.resolutions[index]
        if resolution.status == "resolved":
            raise ApiError(
                409, "place_already_resolved", f"Place {index} was resolved automatically."
            )
        return resolution

    def _places_file(self, run_dir: Path, status: RunStatus) -> PlaceResolutionFile:
        if not (run_dir / PLACES_FILE).exists() or status == "preparing":
            raise ApiError(409, "not_ready", "The places of this run are not available yet.")
        return self._load(run_dir, PLACES_FILE, PlaceResolutionFile)

    def _place_views(
        self, run_dir: Path, places: PlaceResolutionFile, state: WebState
    ) -> list[PlaceView]:
        confirmed = None
        if (run_dir / CONFIRMED_FILE).exists():
            confirmed = self._load(run_dir, CONFIRMED_FILE, PlaceResolutionFile)
        destination = places.destination
        views = []
        for index, resolution in enumerate(places.resolutions):
            pending = resolution.status != "resolved"
            decision, selected = None, None
            after = resolution
            if confirmed is not None and pending:
                after = confirmed.resolutions[index]
                decision = "chosen" if after.status == "resolved" else "skipped"
                selected = after.place.provider_id if after.place else None
            resolved = after.place if after.status == "resolved" else None
            views.append(
                PlaceView(
                    index=index,
                    place_name=resolution.place_name,
                    claim_ids=resolution.claim_ids,
                    status=resolution.status,
                    reason=resolution.reason,
                    needs_confirmation=pending,
                    hint=match_hint(resolution.candidates, resolution.place_name)
                    if pending
                    else None,
                    candidates=self._candidate_views(resolution.candidates, destination),
                    searches=[
                        SearchView(
                            name=r.name,
                            hint=match_hint(r.candidates, r.name),
                            candidates=self._candidate_views(r.candidates, destination),
                        )
                        for r in state.searches
                        if r.index == index
                    ],
                    decision=decision,
                    selected_provider_id=selected,
                    resolved_place=self._candidate_views([resolved], destination)[0]
                    if resolved is not None
                    else None,
                )
            )
        return views

    @staticmethod
    def _candidate_views(
        candidates: list[PlaceCandidate], destination: str | None
    ) -> list[CandidateView]:
        parts = destination_parts(destination)
        return [
            CandidateView(
                provider_id=c.provider_id,
                name=c.name,
                display_name=c.display_name,
                category=c.category,
                area=area_check(c, parts),
                website=c.website,
                website_url=website_url(c.website),
            )
            for c in candidates
        ]

    # --- Run directories, state, and locks --------------------------------------

    def _run_dir(self, run_id: str) -> Path:
        """The directory of an existing web run; only server-made ids are accepted."""
        if not RUN_ID_PATTERN.match(run_id):
            raise ApiError(404, "run_not_found", "No such run.")
        run_dir = self.root / run_id
        root = self.root.resolve()
        if run_dir.resolve().parent != root or not (run_dir / STATE_FILE).is_file():
            raise ApiError(404, "run_not_found", "No such run.")
        return run_dir

    def _open(self, run_id: str) -> tuple[Path, WebState, RunManifest]:
        run_dir = self._run_dir(run_id)
        return run_dir, self._state(run_dir), self._load(run_dir, MANIFEST_FILE, RunManifest)

    def _status(self, run_id: str, run_dir: Path, state: WebState) -> RunStatus:
        """The saved status, except that a phase no longer running here is interrupted."""
        if state.status in ("preparing", "verifying"):
            with self._guard:
                running = run_id in self._active
            return state.status if running else "interrupted"
        if state.status == "needs_confirmation" and (run_dir / CONFIRMED_FILE).exists():
            return "ready_to_verify"  # confirmed, but the state was not updated
        return state.status

    def _completed(self, run_id: str) -> Path:
        run_dir, state, _ = self._open(run_id)
        if self._status(run_id, run_dir, state) != "completed":
            raise ApiError(409, "not_completed", "This run has not completed.")
        return run_dir

    def _acquire(self, run_id: str) -> threading.Lock:
        with self._guard:
            lock = self._locks.setdefault(run_id, threading.Lock())
        if not lock.acquire(blocking=False):
            raise ApiError(409, "run_busy", "This run is busy. Try again when it has finished.")
        return lock

    def _locked(self, run_id: str) -> "_Held":
        return _Held(self._acquire(run_id))

    def _state(self, run_dir: Path) -> WebState:
        return self._load(run_dir, STATE_FILE, WebState)

    def _save(self, run_dir: Path, state: WebState) -> None:
        write_json_file(run_dir / STATE_FILE, state.model_dump_json(indent=2), overwrite=True)

    def _read(self, run_dir: Path, name: str) -> str:
        try:
            with (run_dir / name).open(encoding="utf-8", newline="") as file:
                return file.read()
        except (OSError, UnicodeDecodeError) as exc:
            raise ApiError(500, "run_corrupt", "A file of this run cannot be read.") from exc

    def _load[ModelT: BaseModel](self, run_dir: Path, name: str, model: type[ModelT]) -> ModelT:
        try:
            return model.model_validate_json(self._read(run_dir, name))
        except ValidationError as exc:
            raise ApiError(500, "run_corrupt", "A file of this run is not valid.") from exc


class _Held:
    """Releases an already acquired lock when the block ends."""

    def __init__(self, lock: threading.Lock) -> None:
        self._lock = lock

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        self._lock.release()


def website_url(website: str | None) -> str | None:
    """A link for the browser: `safe_url` (plain http(s) with a host), and additionally
    no credentials, no localhost, and no IP literal that is not public.

    Host names are not resolved (no DNS request); a name that points to a private
    address is only caught by the fetcher, which never uses this link.
    """
    url = safe_url(website)
    if url is None:
        return None
    parts = urlsplit(url)
    host = (parts.hostname or "").rstrip(".")
    if parts.username is not None or parts.password is not None:
        return None
    if host == "localhost" or host.endswith(".localhost"):
        return None
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return url
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return url if ip.is_global and not ip.is_multicast else None


def _safe_message(exc: RunError, run_dir: Path) -> str:
    """The pipeline's own message, without local paths."""
    message = str(exc)
    for prefix in (str(run_dir.resolve()), str(run_dir)):
        message = message.replace(prefix + os.sep, "").replace(prefix, "the run directory")
    return message
