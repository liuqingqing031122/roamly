"""End-to-end run: guide text to Markdown report, with files in one run directory (M5.2).

The steps call the existing stage functions unchanged:

1. extract claims (M1)          -> extraction.json
2. resolve places (M2)          -> places.json
3. confirm places (M2, person)  -> places.confirmed.json
4. fetch official websites (M3) -> pages.json
5. extract evidence (M3.2)      -> evidence.json
6. verify claims (M4)           -> verification.json
7. write the report (M5.1)      -> report.md

The run directory also holds `guide.txt` (an exact copy of the guide) and `run.json`
(the guide's SHA-256 and the destination). Every stage file embeds its upstream data,
so claim ids link the guide excerpts, evidence, verdicts, and report.

Resume is conservative. The guide and destination must match `run.json`. A stage file
that exists is reused only if it loads, embeds exactly the upstream file it was built
from, and was made with the current prompt version; otherwise resuming is refused. A
missing file is computed again, and so is every later stage. The report is always
written again.

Place confirmation needs a person: places that are not resolved are never fetched,
and without an interactive terminal the run stops before fetching.

Retrieval mode (Phase 1): with `Services.crawl` and `Services.retrieval` set
("multi-page"), step 4 also fetches relevant linked pages of each official site and
step 5 retrieves the top-k chunks of all of a place's pages for each claim. Without
them ("single-page", the baseline), only the homepage is read, as before. The settings
are saved in pages.json and evidence.json, and resuming with other settings is refused.

Agent mode (Phase 2, `Services.agent` set, "agent"): step 4 is the multi-page step and
also records every same-site link (`site_links`); step 5 runs the bounded tool-calling
agent per claim (`agent.py`), which may fetch more pages of the confirmed official
site before the unchanged evidence extraction. A claim whose agent fails or reaches a
limit falls back to the multi-page result. Never the default.
"""

import hashlib
import os
import re
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import AwareDatetime, BaseModel, ValidationError

from roamly.agent import AGENT_PROMPT_VERSION, extract_evidence_agent
from roamly.agent_models import AgentSettings
from roamly.cli import PROVIDER_ENV, CLIError, read_source_text
from roamly.evaluation.predictions import write_json_file
from roamly.evidence import DEFAULT_CACHE_DIR as EVIDENCE_CACHE_DIR
from roamly.evidence import EvidenceCache, extract_evidence, extract_evidence_retrieved
from roamly.evidence_cli import EvidenceFile
from roamly.evidence_prompt import EVIDENCE_PROMPT_VERSION
from roamly.extraction import ExtractionResult, find_excerpt
from roamly.extraction_cache import ExtractionCache
from roamly.llm import LLMAPIError, LLMError, LLMUsage, UsageMeter
from roamly.llm.deepseek import DEFAULT_MODEL, MODEL_ENV, DeepSeekClient
from roamly.pipeline import extract_claims
from roamly.places import PlaceSearch, resolve_places
from roamly.places_cli import PlaceResolutionFile
from roamly.places_confirm import Cancelled, Session, confirm_places, pending_places
from roamly.places_nominatim import DEFAULT_CACHE_DIR as PLACES_CACHE_DIR
from roamly.report import ReportError, render_report
from roamly.retrieval import RetrievalSettings
from roamly.site_crawl import CrawlSettings, SiteLink, fetch_official_sites
from roamly.verification import DEFAULT_CACHE_DIR as VERIFICATION_CACHE_DIR
from roamly.verification import VerificationCache, verify_claims
from roamly.verification_cli import VerificationFile
from roamly.verification_prompt import VERIFICATION_PROMPT_VERSION
from roamly.web_fetch import DEFAULT_CACHE_DIR as PAGES_CACHE_DIR
from roamly.web_fetch import WebsiteFetcher, fetch_official_websites
from roamly.web_fetch_cli import SourcePageFile

EXTRACTION_CACHE_DIR = Path(".roamly_cache/extractions")  # as in `roamly-extract`
RETRIEVAL_ENV = "ROAMLY_RETRIEVAL"
RetrievalMode = Literal["multi-page", "single-page", "agent"]
RETRIEVAL_MODES: tuple[RetrievalMode, ...] = ("multi-page", "single-page", "agent")
DEFAULT_RUNS_DIR = Path(".roamly_runs")
RUN_FORMAT_VERSION = 1

MANIFEST_FILE = "run.json"
GUIDE_FILE = "guide.txt"
EXTRACTION_FILE = "extraction.json"
PLACES_FILE = "places.json"
CONFIRMED_FILE = "places.confirmed.json"
PAGES_FILE = "pages.json"
EVIDENCE_FILE = "evidence.json"
VERIFICATION_FILE = "verification.json"
REPORT_FILE = "report.md"

STEPS = (
    "Extracting claims",
    "Resolving places",
    "Confirming places",
    "Fetching official websites",
    "Extracting evidence",
    "Verifying claims",
    "Generating report",
)

ModelT = TypeVar("ModelT", bound=BaseModel)

_RESUME_ADVICE = (
    "Delete it and the files of the later steps to compute them again, or start a new run"
)


class LLMIdentity(BaseModel):
    """The LLM a person configures: provider and model (no other settings, no key)."""

    provider: str
    model: str

    def __str__(self) -> str:
        return f"{self.provider}/{self.model}"


class RunManifest(BaseModel):
    """`run.json`: the inputs a run directory belongs to."""

    format_version: Literal[1] = RUN_FORMAT_VERSION
    created_at: AwareDatetime
    guide_name: str  # the file name the guide was read from
    guide_sha256: str
    destination: str
    # The LLM that made extraction.json, recorded after step 1 succeeds. Evidence and
    # verification files record their own `model_settings`. None in run.json files
    # written before this field existed.
    extraction_llm: LLMIdentity | None = None


def configured_llm_from_env() -> LLMIdentity:
    """The LLM the environment configures, read like `create_client_from_env` but
    without needing an API key."""
    return LLMIdentity(
        provider=os.environ.get(PROVIDER_ENV) or "deepseek",
        model=os.environ.get(MODEL_ENV) or DEFAULT_MODEL,
    )


class RunError(Exception):
    """The run cannot start or resume; nothing was changed by the failed check."""


class StageError(RunError):
    """A step failed; files written by earlier steps are kept."""

    def __init__(self, step: int, message: str) -> None:
        super().__init__(f"Step {step}/{len(STEPS)} ({STEPS[step - 1].lower()}) failed: {message}")
        self.step = step


class ConfirmationRequired(RunError):
    """Places need a person's confirmation, but there is no interactive terminal."""


class ConfirmationCancelled(RunError):
    """The person quit the place confirmation."""


@dataclass
class Services:
    """External dependencies, replaceable in tests. Created only when a step needs them."""

    client_factory: Callable[[], DeepSeekClient]
    search_factory: Callable[[Path | None], PlaceSearch]
    fetcher_factory: Callable[[Path | None, bool], WebsiteFetcher]
    input_fn: Callable[[str], str] = input
    interactive: bool = True
    # Compared on resume with the LLM recorded for each LLM step; needs no API key.
    configured_llm: Callable[[], LLMIdentity] = configured_llm_from_env
    # Multi-page retrieval; both None reads only the homepage (the single-page baseline).
    crawl: CrawlSettings | None = None
    retrieval: RetrievalSettings | None = None
    # Agent mode (needs crawl and retrieval too); None for the fixed pipelines.
    agent: AgentSettings | None = None


def retrieval_settings(mode: RetrievalMode) -> dict[str, Any]:
    """`Services` fields for a retrieval mode, with the default limits."""
    if mode == "multi-page":
        return {"crawl": CrawlSettings(), "retrieval": RetrievalSettings(), "agent": None}
    if mode == "agent":
        return {
            "crawl": CrawlSettings(),
            "retrieval": RetrievalSettings(),
            "agent": agent_settings_from_env(),
        }
    return {"crawl": None, "retrieval": None, "agent": None}


AGENT_ENV_PREFIX = "ROAMLY_AGENT_"


def agent_settings_from_env() -> AgentSettings:
    """`AgentSettings` with limits overridden by ROAMLY_AGENT_<FIELD> variables.

    For example ROAMLY_AGENT_MAX_ITERATIONS=3 for a smoke test. Unset variables keep
    the defaults; invalid values raise `ValueError` naming the variable. The settings
    used are recorded in evidence.json, so a run resumes only with the same values.
    """
    overrides = {}
    for name in AgentSettings.model_fields:
        value = os.environ.get(f"{AGENT_ENV_PREFIX}{name.upper()}", "").strip()
        if value:
            overrides[name] = value
    try:
        return AgentSettings.model_validate(overrides)
    except ValidationError as exc:
        fields = sorted({f"{AGENT_ENV_PREFIX}{str(e['loc'][0]).upper()}" for e in exc.errors()})
        raise ValueError(f"Invalid agent limit in {', '.join(fields)}") from exc


def mode_name(retrieval: BaseModel | None, agent: BaseModel | None) -> RetrievalMode:
    if agent is not None:
        return "agent"
    return "multi-page" if retrieval is not None else "single-page"


def retrieval_mode_from_env() -> RetrievalMode:
    """ROAMLY_RETRIEVAL: "multi-page" (default), "single-page", or "agent"."""
    value = os.environ.get(RETRIEVAL_ENV, "").strip() or "multi-page"
    if value not in RETRIEVAL_MODES:
        raise ValueError(f"{RETRIEVAL_ENV} must be one of {', '.join(RETRIEVAL_MODES)}")
    return value  # type: ignore[return-value]


@dataclass
class RunResult:
    run_dir: Path
    report_path: Path
    verification: VerificationFile
    reused: list[str] = field(default_factory=list)  # stage files reused by --resume


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def default_run_dir(guide_path: Path, now: datetime) -> Path:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", guide_path.stem).strip("-") or "guide"
    return DEFAULT_RUNS_DIR / f"{now.astimezone(UTC):%Y%m%d-%H%M%S}-{slug}"


def run_pipeline(
    guide_path: Path,
    destination: str,
    run_dir: Path,
    services: Services,
    *,
    resume: bool = False,
    use_cache: bool = True,
    say: Callable[[str], None] = print,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> RunResult:
    """Run every step and write the report. Raises `RunError` subclasses on failure."""
    if not destination.strip():
        raise RunError("A destination is required, e.g. --destination 'Porto, Portugal'")
    try:
        guide_text = read_source_text(guide_path)
    except CLIError as exc:
        raise RunError(str(exc)) from exc
    run = _Run(run_dir, services, resume=resume, use_cache=use_cache, say=say)
    run.prepare(guide_path.name, guide_text, destination, now())
    result = run.execute(guide_text, destination, now)
    assert isinstance(result, RunResult)
    return result


def create_run(
    run_dir: Path, guide_text: str, guide_name: str, destination: str, *, now: datetime
) -> RunManifest:
    """Start a run directory with `guide.txt` and `run.json`; no step runs yet.

    Refuses a directory that is not empty. The steps then run with `prepare_places`
    and `finish_run`, which resume from the files in the directory.
    """
    if not destination.strip():
        raise RunError("A destination is required")
    if run_dir.exists() and any(run_dir.iterdir()):
        raise RunError(
            f"Run directory is not empty: {run_dir} "
            "(use --resume to continue it, or choose another --run-dir)"
        )
    manifest = RunManifest(
        created_at=now,
        guide_name=guide_name,
        guide_sha256=sha256_text(guide_text),
        destination=destination,
    )
    path = run_dir / GUIDE_FILE
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # An exact copy of the guide text as read (newline="" keeps line endings).
        with path.open("x", encoding="utf-8", newline="") as file:
            file.write(guide_text)
        write_json_file(run_dir / MANIFEST_FILE, manifest.model_dump_json(indent=2))
    except OSError as exc:
        raise RunError(f"Cannot write {run_dir}: {exc.strerror}") from exc
    return manifest


def prepare_places(
    run_dir: Path,
    services: Services,
    *,
    use_cache: bool = True,
    say: Callable[[str], None] = print,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> PlaceResolutionFile:
    """Steps 1-2 of a run made by `create_run`: claims and places, then stop.

    Resumes like `--resume`: consistent files are reused, missing ones computed.
    """
    result = _continue(run_dir, services, places_only=True, use_cache=use_cache, say=say, now=now)
    assert isinstance(result, PlaceResolutionFile)
    return result


def finish_run(
    run_dir: Path,
    services: Services,
    *,
    use_cache: bool = True,
    say: Callable[[str], None] = print,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> RunResult:
    """All steps of a run made by `create_run`, reusing every consistent file.

    Place confirmation is not interactive here: when places still need a person,
    `places.confirmed.json` must already exist, or `ConfirmationRequired` is raised.
    """
    result = _continue(run_dir, services, places_only=False, use_cache=use_cache, say=say, now=now)
    assert isinstance(result, RunResult)
    return result


def _continue(
    run_dir: Path,
    services: Services,
    *,
    places_only: bool,
    use_cache: bool,
    say: Callable[[str], None],
    now: Callable[[], datetime],
) -> RunResult | PlaceResolutionFile:
    run = _Run(run_dir, services, resume=True, use_cache=use_cache, say=say)
    manifest = run._load(MANIFEST_FILE, RunManifest)
    guide_text = run._read_text(GUIDE_FILE)
    if guide_text is None:
        raise RunError(f"Cannot resume: {run_dir / GUIDE_FILE} is missing or unreadable")
    run.prepare(manifest.guide_name, guide_text, manifest.destination, now())
    return run.execute(guide_text, manifest.destination, now, places_only=places_only)


class _Run:
    def __init__(
        self,
        run_dir: Path,
        services: Services,
        *,
        resume: bool,
        use_cache: bool,
        say: Callable[[str], None],
    ) -> None:
        self.dir = run_dir
        self.services = services
        self.resume = resume
        self.use_cache = use_cache
        self.say = say
        # Once a step is computed again, every later file is replaced.
        self.recomputing = not resume
        self.reused: list[str] = []
        self._client: DeepSeekClient | None = None
        self._search: PlaceSearch | None = None
        self._configured: LLMIdentity | None = None
        self._evidence_cache: EvidenceCache | None = None
        self.manifest: RunManifest  # set by prepare()

    # --- Setup ------------------------------------------------------------------

    def prepare(self, guide_name: str, guide_text: str, destination: str, now: datetime) -> None:
        digest = sha256_text(guide_text)
        if not self.resume:
            self.manifest = create_run(self.dir, guide_text, guide_name, destination, now=now)
            return

        manifest = self._load(MANIFEST_FILE, RunManifest)
        if manifest.guide_sha256 != digest:
            raise RunError(
                f"Cannot resume: the guide differs from the one this run was made for "
                f"({manifest.guide_name}). Start a new run."
            )
        if manifest.destination != destination:
            raise RunError(
                f"Cannot resume: this run was made for destination {manifest.destination!r}, "
                f"not {destination!r}. Start a new run."
            )
        copy = self._read_text(GUIDE_FILE)
        if copy is None or sha256_text(copy) != digest:
            raise RunError(f"Cannot resume: {self.dir / GUIDE_FILE} is missing or was changed")
        self.manifest = manifest

    # --- Steps ------------------------------------------------------------------

    def execute(
        self,
        guide_text: str,
        destination: str,
        now: Callable[[], datetime],
        *,
        places_only: bool = False,
    ) -> RunResult | PlaceResolutionFile:
        extraction = self._step(
            1,
            EXTRACTION_FILE,
            ExtractionResult,
            check=lambda e: (
                _check_extraction(e, guide_text)
                or _check_llm(self.manifest.extraction_llm, self._configured_llm())
            ),
            compute=lambda: self._extract(guide_text),
        )
        self.say(
            f"      {len(extraction.claims)} claims ({len(extraction.skipped)} skipped statements)"
        )

        places = self._step(
            2,
            PLACES_FILE,
            PlaceResolutionFile,
            check=lambda p: _check_places(p, extraction, destination),
            compute=lambda: self._resolve(extraction, destination),
        )
        counts = Counter(r.status for r in places.resolutions)
        self.say(
            f"      {len(places.resolutions)} places ({counts['resolved']} resolved, "
            f"{counts['ambiguous']} ambiguous, {counts['unresolved']} unresolved)"
        )
        if unresolved := [r for r in places.resolutions if r.status == "unresolved"]:
            # "unresolved" does not mean nothing was found: say how many have candidates.
            with_candidates = sum(bool(r.candidates) for r in unresolved)
            self.say(
                f"      unresolved: {with_candidates} with candidates to review, "
                f"{len(unresolved) - with_candidates} without candidates"
            )
        if places_only:
            return places

        confirmed = self._step(
            3,
            CONFIRMED_FILE,
            PlaceResolutionFile,
            check=lambda c: check_confirmation(places, c),
            compute=lambda: self._confirm(places),
        )
        resolved = sum(r.status == "resolved" for r in confirmed.resolutions)
        self.say(
            f"      {resolved} of {len(confirmed.resolutions)} places resolved; "
            "only these are fetched"
        )

        pages = self._step(
            4,
            PAGES_FILE,
            SourcePageFile,
            check=lambda p: (
                _check_embedded(p.places, confirmed, CONFIRMED_FILE)
                or _check_setting("discovery settings", p.crawl, self.services.crawl)
                or _check_link_index(p, self.services)
            ),
            compute=lambda: self._fetch(confirmed),
        )
        counts = Counter(p.status for p in pages.pages)
        linked = sum(p.page_role == "linked" for p in pages.pages)
        self.say(
            f"      {len(pages.pages)} pages ({counts['fetched']} fetched, "
            f"{counts['skipped']} skipped, {counts['failed']} failed"
            + (f"; {linked} linked pages)" if pages.crawl else ")")
        )

        evidence = self._step(
            5,
            EVIDENCE_FILE,
            EvidenceFile,
            check=lambda e: (
                _check_embedded(e.pages, pages, PAGES_FILE)
                or _check_evidence_mode(e, self.services)
                or _check_prompt(e.prompt_version, EVIDENCE_PROMPT_VERSION)
                or _check_llm(_recorded_llm(e.model_settings), self._configured_llm())
            ),
            compute=lambda: self._extract_evidence(pages),
        )
        counts = Counter(c.status for c in evidence.claims)
        self.say(
            f"      {counts['found']} found, {counts['none_found']} none found, "
            f"{counts['page_unavailable']} page unavailable, {counts['failed']} failed"
        )
        self._say_usage(evidence.usage)
        if evidence.agent is not None:
            traces = [c.agent for c in evidence.claims if c.agent is not None]
            fallback = sum(t.outcome == "fallback" for t in traces)
            calls = sum(len(t.tool_calls) for t in traces)
            tokens = sum(t.input_tokens + t.output_tokens for t in traces)
            self.say(
                f"      agent: {len(traces) - fallback} claims by the agent, {fallback} fell "
                f"back to multi-page; {calls} tool calls, {len(evidence.agent_pages)} extra "
                f"pages, {tokens} agent tokens"
            )

        verification = self._step(
            6,
            VERIFICATION_FILE,
            VerificationFile,
            check=lambda v: (
                _check_embedded(v.evidence, evidence, EVIDENCE_FILE)
                or _check_prompt(v.prompt_version, VERIFICATION_PROMPT_VERSION)
                or _check_llm(_recorded_llm(v.model_settings), self._configured_llm())
            ),
            compute=lambda: self._verify(evidence),
        )
        self._say_usage(verification.usage)

        self._progress(7)
        try:
            report = render_report(verification, generated_at=now())
        except ReportError as exc:
            raise StageError(7, str(exc)) from exc
        # The report is derived data and always written again on resume.
        self._write(REPORT_FILE, report.rstrip("\n"), step=7, overwrite=self.resume)
        self.say(f"      saved {REPORT_FILE}")
        return RunResult(self.dir, self.dir / REPORT_FILE, verification, self.reused)

    def _extract(self, guide_text: str) -> ExtractionResult:
        client = self._llm(1)
        cache = ExtractionCache(EXTRACTION_CACHE_DIR, client.settings) if self.use_cache else None
        try:
            extraction = extract_claims(guide_text, client, cache)
        except LLMError as exc:
            raise StageError(1, _llm_message(exc)) from exc
        recorded = _recorded_llm(client.settings)
        if recorded is not None:
            self.manifest = self.manifest.model_copy(update={"extraction_llm": recorded})
            self._write(
                MANIFEST_FILE, self.manifest.model_dump_json(indent=2), step=1, overwrite=True
            )
        return extraction

    def _resolve(self, extraction: ExtractionResult, destination: str) -> PlaceResolutionFile:
        resolutions = resolve_places(extraction, destination, self._places(2))
        return PlaceResolutionFile(
            destination=destination, extraction=extraction, resolutions=resolutions
        )

    def _confirm(self, places: PlaceResolutionFile) -> PlaceResolutionFile:
        pending = pending_places(places)
        if not pending:
            self.say("      nothing to confirm")
            return places
        if not self.services.interactive:
            names = ", ".join(r.place_name for r in pending)
            raise ConfirmationRequired(
                f"{len(pending)} place(s) need manual confirmation: {names}. "
                "Run again with --resume in an interactive terminal, or confirm them with "
                f"`roamly-confirm {self.dir / PLACES_FILE}` and then resume."
            )
        session = Session(
            places.destination,
            lambda: self._places(3),
            self.services.input_fn,
            cached=self.use_cache,
        )
        try:
            return confirm_places(places, session)
        except (Cancelled, KeyboardInterrupt) as exc:
            raise ConfirmationCancelled(
                "Place confirmation cancelled; no report was written. "
                "Run again with --resume to continue."
            ) from exc

    def _fetch(self, confirmed: PlaceResolutionFile) -> SourcePageFile:
        cache_dir = PAGES_CACHE_DIR if self.use_cache else None
        try:
            fetcher = self.services.fetcher_factory(cache_dir, False)
        except (CLIError, ValueError) as exc:
            raise StageError(4, str(exc)) from exc
        if self.services.crawl is None:
            return SourcePageFile(
                places=confirmed, pages=fetch_official_websites(confirmed.resolutions, fetcher)
            )
        links: list[SiteLink] | None = [] if self.services.agent is not None else None
        pages, log = fetch_official_sites(
            confirmed.resolutions, fetcher, self.services.crawl, links_out=links
        )
        return SourcePageFile(
            places=confirmed,
            pages=pages,
            crawl=self.services.crawl,
            crawl_log=log,
            site_links=links,
        )

    def _extract_evidence(self, pages: SourcePageFile) -> EvidenceFile:
        meter = UsageMeter(self._llm(5))
        result = self._extract_evidence_with(pages, meter)
        cache_hits = self._evidence_cache.hits if self._evidence_cache else 0
        return result.model_copy(
            update={"usage": meter.usage.model_copy(update={"cache_hits": cache_hits})}
        )

    def _extract_evidence_with(self, pages: SourcePageFile, client: UsageMeter) -> EvidenceFile:
        cache = EvidenceCache(EVIDENCE_CACHE_DIR, client.settings) if self.use_cache else None
        self._evidence_cache = cache
        retrieval = self.services.retrieval
        if self.services.agent is not None:
            return self._extract_evidence_agent(pages, client, cache)
        if retrieval is None:
            claims, issues = extract_evidence(
                pages.places.extraction.claims, pages.pages, client, cache
            )
        else:
            claims, issues = extract_evidence_retrieved(
                pages.places.extraction.claims, pages.pages, client, cache, settings=retrieval
            )
        return EvidenceFile(
            prompt_version=EVIDENCE_PROMPT_VERSION,
            model_settings=dict(client.settings),
            pages=pages,
            claims=claims,
            issues=issues,
            retrieval=retrieval,
        )

    def _extract_evidence_agent(
        self, pages: SourcePageFile, client: UsageMeter, cache: EvidenceCache | None
    ) -> EvidenceFile:
        agent, retrieval, crawl = (
            self.services.agent,
            self.services.retrieval,
            self.services.crawl,
        )
        if retrieval is None or crawl is None or agent is None:
            raise StageError(5, "agent mode needs multi-page discovery and retrieval settings")
        if pages.site_links is None:
            raise StageError(5, f"{PAGES_FILE} has no link index for agent mode")
        try:
            cache_dir = PAGES_CACHE_DIR if self.use_cache else None
            fetcher = self.services.fetcher_factory(cache_dir, False)
        except (CLIError, ValueError) as exc:
            raise StageError(5, str(exc)) from exc
        result = extract_evidence_agent(
            pages.places.extraction.claims,
            pages.pages,
            pages.site_links,
            client,
            fetcher,
            cache,
            retrieval=retrieval,
            agent=agent,
            crawl=crawl,
        )
        return EvidenceFile(
            prompt_version=EVIDENCE_PROMPT_VERSION,
            model_settings=dict(client.settings),
            pages=pages,
            claims=result.claims,
            issues=result.issues,
            retrieval=retrieval,
            agent=agent,
            agent_prompt_version=AGENT_PROMPT_VERSION,
            agent_pages=result.pages,
        )

    def _verify(self, evidence: EvidenceFile) -> VerificationFile:
        client = UsageMeter(self._llm(6))
        cache = (
            VerificationCache(VERIFICATION_CACHE_DIR, client.settings) if self.use_cache else None
        )
        try:
            claims = verify_claims(
                evidence.pages.places.extraction.claims, evidence.claims, client, cache
            )
        except ValueError as exc:
            raise StageError(6, f"inconsistent evidence: {exc}") from exc
        return VerificationFile(
            prompt_version=VERIFICATION_PROMPT_VERSION,
            model_settings=dict(client.settings),
            evidence=evidence,
            claims=claims,
            usage=client.usage.model_copy(update={"cache_hits": cache.hits if cache else 0}),
        )

    # --- Helpers ----------------------------------------------------------------

    def _step(
        self,
        step: int,
        name: str,
        model: type[ModelT],
        *,
        check: Callable[[ModelT], str | None],
        compute: Callable[[], ModelT],
    ) -> ModelT:
        """Reuse a consistent stage file on resume, or compute and save the stage."""
        self._progress(step)
        if not self.recomputing:
            path = self.dir / name
            if path.exists():
                try:
                    loaded = self._load(name, model)
                except RunError as exc:
                    raise RunError(f"{exc}. {_RESUME_ADVICE}") from exc
                if (problem := check(loaded)) is not None:
                    raise RunError(f"Cannot resume: {path} {problem}. {_RESUME_ADVICE}")
                self.reused.append(name)
                self.say(f"      reused {name}")
                return loaded
            self.recomputing = True
        result = compute()
        self._write(name, result.model_dump_json(indent=2), step=step, overwrite=self.resume)
        return result

    def _say_usage(self, usage: LLMUsage | None) -> None:
        if usage is not None:
            failed = f", {usage.failed_calls} failed" if usage.failed_calls else ""
            self.say(
                f"      LLM: {usage.api_calls} API calls{failed}, {usage.cache_hits} cache hits; "
                f"{usage.input_tokens} input / {usage.output_tokens} output tokens"
            )

    def _progress(self, step: int) -> None:
        self.say(f"[{step}/{len(STEPS)}] {STEPS[step - 1]}...")

    def _configured_llm(self) -> LLMIdentity:
        if self._configured is None:
            self._configured = self.services.configured_llm()
        return self._configured

    def _llm(self, step: int) -> DeepSeekClient:
        if self._client is None:
            try:
                self._client = self.services.client_factory()
            except CLIError as exc:
                raise StageError(step, str(exc)) from exc
        return self._client

    def _places(self, step: int) -> PlaceSearch:
        if self._search is None:
            cache_dir = PLACES_CACHE_DIR if self.use_cache else None
            try:
                self._search = self.services.search_factory(cache_dir)
            except CLIError as exc:
                raise StageError(step, str(exc)) from exc
        return self._search

    def _write(self, name: str, content: str, *, step: int | None, overwrite: bool = False) -> None:
        path = self.dir / name
        try:
            write_json_file(path, content, overwrite=overwrite)
        except FileExistsError as exc:
            message = f"{path} already exists"
            raise (StageError(step, message) if step else RunError(message)) from exc
        except OSError as exc:
            message = f"cannot write {path}: {exc.strerror}"
            raise (StageError(step, message) if step else RunError(message)) from exc

    def _read_text(self, name: str) -> str | None:
        try:
            # newline="" keeps line endings, so the guide copy hashes as written.
            with (self.dir / name).open(encoding="utf-8", newline="") as file:
                return file.read()
        except (OSError, UnicodeDecodeError):
            return None

    def _load(self, name: str, model: type[ModelT]) -> ModelT:
        text = self._read_text(name)
        if text is None:
            raise RunError(f"Cannot resume: {self.dir / name} is missing or unreadable")
        try:
            return model.model_validate_json(text)
        except ValidationError as exc:
            raise RunError(
                f"Cannot resume: {self.dir / name} is not a valid {model.__name__} "
                f"({exc.error_count()} errors)"
            ) from exc


# --- Consistency checks for resume (None means consistent) --------------------------


def _dump(model: BaseModel) -> Any:
    return model.model_dump(mode="json")


def _check_extraction(extraction: ExtractionResult, guide_text: str) -> str | None:
    ids = [claim.id for claim in extraction.claims]
    if len(set(ids)) != len(ids):
        return "has duplicate claim ids"
    for claim in extraction.claims:
        if find_excerpt(guide_text, claim.original_excerpt) != claim.original_excerpt:
            return f"has claim {claim.id!r} whose excerpt is not in the guide"
    return None


def _check_places(
    places: PlaceResolutionFile, extraction: ExtractionResult, destination: str
) -> str | None:
    if places.destination != destination:
        return f"was made for destination {places.destination!r}"
    return _check_embedded(places.extraction, extraction, EXTRACTION_FILE)


def check_confirmation(original: PlaceResolutionFile, confirmed: PlaceResolutionFile) -> str | None:
    """Only places that were not resolved may change, and only by manual confirmation."""
    if confirmed.destination != original.destination:
        return f"was made for destination {confirmed.destination!r}"
    if problem := _check_embedded(confirmed.extraction, original.extraction, EXTRACTION_FILE):
        return problem
    if len(confirmed.resolutions) != len(original.resolutions):
        return f"does not list the same places as {PLACES_FILE}"
    for before, after in zip(original.resolutions, confirmed.resolutions, strict=True):
        if (before.place_name, before.claim_ids) != (after.place_name, after.claim_ids):
            return f"does not list the same places as {PLACES_FILE}"
        if _dump(before) == _dump(after):
            continue
        if before.status == "resolved":
            return f"changes the automatically resolved place {before.place_name!r}"
        if (
            after.reason != "manually_confirmed"
            or after.confirmation is None
            or after.confirmation.original_reason != before.reason
        ):
            return f"changes {before.place_name!r} without a manual confirmation"
    return None


def _check_embedded(embedded: BaseModel, upstream: BaseModel, upstream_name: str) -> str | None:
    if _dump(embedded) != _dump(upstream):
        return f"was not made from the current {upstream_name}"
    return None


def _recorded_llm(settings: Mapping[str, Any]) -> LLMIdentity | None:
    provider, model = settings.get("provider"), settings.get("model")
    if isinstance(provider, str) and isinstance(model, str):
        return LLMIdentity(provider=provider, model=model)
    return None


def _check_llm(recorded: LLMIdentity | None, configured: LLMIdentity) -> str | None:
    """Provider and model must match; a file without a usable record is not reused."""
    if recorded is None:
        return "does not record which LLM model made it (made by an older version)"
    if recorded != configured:
        return (
            f"was made with the LLM {recorded}, but the configured LLM is {configured} "
            f"({PROVIDER_ENV} / {MODEL_ENV})"
        )
    return None


def _check_setting(name: str, saved: BaseModel | None, current: BaseModel | None) -> str | None:
    """Settings must match; None means the single-page baseline."""
    if saved == current:
        return None
    mode = {True: "single-page", False: "multi-page"}
    if (saved is None) != (current is None):
        return (
            f"was made in {mode[saved is None]} retrieval mode, but the current mode is "
            f"{mode[current is None]} (--retrieval / {RETRIEVAL_ENV})"
        )
    return f"was made with other {name}"


def _check_link_index(pages: SourcePageFile, services: Services) -> str | None:
    if services.agent is not None and pages.site_links is None:
        return "has no link index (made in multi-page retrieval mode), which agent mode needs"
    return None


def _check_evidence_mode(evidence: EvidenceFile, services: Services) -> str | None:
    saved = mode_name(evidence.retrieval, evidence.agent)
    current = mode_name(services.retrieval, services.agent)
    if saved != current:
        return (
            f"was made in {saved} retrieval mode, but the current mode is {current} "
            f"(--retrieval / {RETRIEVAL_ENV})"
        )
    if evidence.retrieval != services.retrieval:
        return "was made with other retrieval settings"
    if evidence.agent != services.agent:
        return "was made with other agent settings"
    if evidence.agent is not None and evidence.agent_prompt_version != AGENT_PROMPT_VERSION:
        return (
            f"was made with agent prompt {evidence.agent_prompt_version!r}, "
            f"not the current {AGENT_PROMPT_VERSION!r}"
        )
    return None


def _check_prompt(saved: str, current: str) -> str | None:
    if saved != current:
        return f"was made with prompt {saved!r}, not the current {current!r}"
    return None


def _llm_message(exc: LLMError) -> str:
    """A short message without provider response details."""
    status = (
        f" (HTTP {exc.status_code})" if isinstance(exc, LLMAPIError) and exc.status_code else ""
    )
    return f"the LLM call failed: {type(exc).__name__}{status}"
