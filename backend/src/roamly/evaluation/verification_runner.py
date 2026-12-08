"""Runs the existing verification pipeline over the verification evaluation dataset.

For each selected case the runner calls the production stage functions unchanged:

1. Place resolution (`resolve_places`), only for cases with a recorded place search.
   It replays the recorded candidates through `FakePlaceSearch`, so it needs no
   network, and its outcome is measured on its own (correct, wrong, or needs a
   person). Verification never depends on it: it always uses the place a person
   confirmed, which the dataset records explicitly. Nothing is guessed.
2. Evidence extraction (`extract_evidence`) on the frozen source snapshots, given to
   the pipeline as fetched `SourcePage`s (no network).
3. Verification (`verify_claims`).

Claims whose type the pipeline does not support are not sent to the LLM; they are
reported as `not_checked`, as extraction would skip them (`unsupported_type`).

Only `reviewed` cases are scored, unless `include_pending` is set, which makes the
whole run provisional. Incomplete and rejected cases are never run.
"""

import hashlib
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, ValidationError, model_validator

from roamly.domain import Claim
from roamly.evaluation.dataset import format_validation_error
from roamly.evaluation.git_info import GitInfo, read_git_info
from roamly.evaluation.predictions import CaseError, RunFileError, write_json_file
from roamly.evaluation.runner import UsageRecorder
from roamly.evaluation.verification_dataset import (
    PIPELINE_CLAIM_TYPES,
    LoadedVerificationDataset,
    ReviewStatus,
    VerificationCase,
)
from roamly.evaluation.verification_metrics import (
    CaseScore,
    PredictedLabel,
    ResolutionOutcome,
    VerificationMetrics,
    compute_metrics,
    excerpt_matches,
)
from roamly.evidence import (
    ClaimEvidence,
    EvidenceCache,
    extract_evidence,
    extract_evidence_retrieved,
    split_text,
)
from roamly.evidence_prompt import EVIDENCE_PROMPT_VERSION, EVIDENCE_SYSTEM_PROMPT
from roamly.extraction import ExtractionResult, find_excerpt
from roamly.llm import LLMClient
from roamly.places import FakePlaceSearch, ResolutionReason, ResolutionStatus, resolve_places
from roamly.retrieval import RetrievalSettings
from roamly.verification import ClaimVerification, VerificationCache, verify_claims
from roamly.verification_prompt import VERIFICATION_PROMPT_VERSION, VERIFICATION_SYSTEM_PROMPT
from roamly.web_fetch import SourcePage

logger = logging.getLogger(__name__)

RUN_FORMAT_VERSION = 1
# Every case is verified on its own, as claim "claim-1" of a one-claim guide.
CLAIM_ID = "claim-1"


class _RunModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DatasetRef(_RunModel):
    name: str
    version: str
    path: str
    sha256: str
    cases: int
    reviewed: int
    pending_review: int
    rejected: int
    incomplete: int


class RunConfig(_RunModel):
    # The client's non-secret request settings (never the API key).
    model_settings: dict[str, Any] | None
    evidence_prompt_version: str
    evidence_system_prompt_sha256: str
    verification_prompt_version: str
    verification_system_prompt_sha256: str
    cache_enabled: bool
    include_pending: bool
    git_commit: str | None
    git_dirty: bool | None
    # Multi-page retrieval (Phase 1); None is the single-page baseline of Phase 0.
    retrieval: RetrievalSettings | None = None


class ResolutionRecord(_RunModel):
    status: ResolutionStatus
    reason: ResolutionReason
    chosen_candidate_id: str | None
    outcome: ResolutionOutcome


class CaseRun(_RunModel):
    case_id: str
    review_status: ReviewStatus
    # What happened, in a few words, e.g. "claim type not supported".
    detail: str
    place_resolution: ResolutionRecord | None = None
    evidence: ClaimEvidence | None = None
    evidence_issues: int = 0
    verification: ClaimVerification | None = None
    error: CaseError | None = None
    score: CaseScore


class Exclusions(_RunModel):
    """Dataset cases that were not run, by reason."""

    pending_review: list[str] = []
    incomplete: list[str] = []
    rejected: list[str] = []
    not_selected: list[str] = []


class VerificationEvalRun(_RunModel):
    format_version: Literal[1] = RUN_FORMAT_VERSION
    kind: Literal["verification"] = "verification"
    run_id: str
    started_at: AwareDatetime
    finished_at: AwareDatetime
    dataset: DatasetRef
    config: RunConfig
    # True when any scored case is not reviewed: the numbers are not a baseline.
    provisional: bool
    excluded: Exclusions
    cases: list[CaseRun]
    metrics: VerificationMetrics
    limitations: list[str]

    @model_validator(mode="after")
    def check_cases(self) -> Self:
        ids = [case.case_id for case in self.cases]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate case ids")
        if self.provisional != any(c.review_status != "reviewed" for c in self.cases):
            raise ValueError("provisional must be true exactly when a case is not reviewed")
        return self


# --- Selection --------------------------------------------------------------------


def select_cases(
    loaded: LoadedVerificationDataset,
    *,
    include_pending: bool = False,
    case_ids: Sequence[str] | None = None,
) -> tuple[list[VerificationCase], Exclusions]:
    """The cases to run, in dataset order, and the others with the reason.

    Raises `ValueError` for an unknown case id, or a selected case that cannot be
    scored (rejected, incomplete, or pending without `include_pending`).
    """
    cases = loaded.dataset.cases
    if case_ids is not None:
        known = {case.id for case in cases}
        if unknown := [i for i in case_ids if i not in known]:
            raise ValueError(f"Unknown case ids: {', '.join(unknown)}")
    wanted = set(case_ids) if case_ids is not None else None

    selected: list[VerificationCase] = []
    excluded = Exclusions()
    for case in cases:
        if wanted is not None and case.id not in wanted:
            excluded.not_selected.append(case.id)
            continue
        reason = _exclusion(case, loaded, include_pending)
        if reason is None:
            selected.append(case)
            continue
        if wanted is not None:
            raise ValueError(f"Case {case.id} cannot be scored: {reason.replace('_', ' ')}")
        getattr(excluded, reason).append(case.id)
    return selected, excluded


def _exclusion(
    case: VerificationCase, loaded: LoadedVerificationDataset, include_pending: bool
) -> str | None:
    status = case.review.status
    if status == "rejected":
        return "rejected"
    if case.id in loaded.incomplete:
        return "incomplete"
    if status == "pending_review" and not include_pending:
        return "pending_review"
    return None


def planned_llm_calls(
    cases: Sequence[VerificationCase],
    loaded: LoadedVerificationDataset,
    retrieval: RetrievalSettings | None = None,
) -> int:
    """An upper bound of the LLM calls a run makes without cache hits.

    Single-page: one evidence call per chunk of the source page the pipeline reads
    (the first one). Multi-page retrieval: one evidence call. Plus one verification
    call, for each claim of a supported type.
    """
    total = 0
    for case in cases:
        if case.claim.claim_type in PIPELINE_CLAIM_TYPES:
            if retrieval is not None:
                total += 2
            else:
                total += len(split_text(loaded.snapshots[case.place.source_ids[0]])) + 1
    return total


# --- Running ----------------------------------------------------------------------


def run_verification_evaluation(
    loaded: LoadedVerificationDataset,
    client: LLMClient,
    *,
    model_settings: Mapping[str, Any] | None,
    include_pending: bool = False,
    case_ids: Sequence[str] | None = None,
    evidence_cache: EvidenceCache | None = None,
    verification_cache: VerificationCache | None = None,
    input_price: float | None = None,
    output_price: float | None = None,
    retrieval: RetrievalSettings | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    git_info: Callable[[], GitInfo] = read_git_info,
    clock: Callable[[], float] = time.perf_counter,
) -> VerificationEvalRun:
    """Run every selected case and compute the metrics. Raises `ValueError` from
    `select_cases` (before any LLM call) or for an incomplete pair of prices."""
    if (input_price is None) != (output_price is None):
        raise ValueError("Give both token prices or neither")
    cases, excluded = select_cases(loaded, include_pending=include_pending, case_ids=case_ids)
    git = git_info()
    started_at = now()

    runs = []
    for index, case in enumerate(cases, start=1):
        run = run_case(
            case, loaded, client, evidence_cache, verification_cache, clock, retrieval=retrieval
        )
        logger.info(
            "Case %s (%d/%d): expected %s, predicted %s",
            case.id,
            index,
            len(cases),
            run.score.expected,
            run.score.predicted,
        )
        runs.append(run)

    dataset = loaded.dataset
    config = RunConfig(
        model_settings=dict(model_settings) if model_settings is not None else None,
        evidence_prompt_version=EVIDENCE_PROMPT_VERSION,
        evidence_system_prompt_sha256=_sha256(EVIDENCE_SYSTEM_PROMPT),
        verification_prompt_version=VERIFICATION_PROMPT_VERSION,
        verification_system_prompt_sha256=_sha256(VERIFICATION_SYSTEM_PROMPT),
        cache_enabled=evidence_cache is not None or verification_cache is not None,
        include_pending=include_pending,
        git_commit=git.commit,
        git_dirty=git.dirty,
        retrieval=retrieval,
    )
    provisional = any(run.review_status != "reviewed" for run in runs)
    return VerificationEvalRun(
        run_id=f"{dataset.dataset}__{dataset.version}__"
        + ("multi-page__" if retrieval is not None else "")
        + f"{started_at:%Y%m%dT%H%M%SZ}",
        started_at=started_at,
        finished_at=now(),
        dataset=DatasetRef(
            name=dataset.dataset,
            version=dataset.version,
            path=str(loaded.path),
            sha256=loaded.sha256,
            cases=len(dataset.cases),
            reviewed=len(loaded.cases_with_status("reviewed")),
            pending_review=len(loaded.cases_with_status("pending_review")),
            rejected=len(loaded.cases_with_status("rejected")),
            incomplete=len(loaded.incomplete),
        ),
        config=config,
        provisional=provisional,
        excluded=excluded,
        cases=runs,
        metrics=compute_metrics(
            [run.score for run in runs], input_price=input_price, output_price=output_price
        ),
        limitations=limitations(config, provisional),
    )


def run_case(
    case: VerificationCase,
    loaded: LoadedVerificationDataset,
    client: LLMClient,
    evidence_cache: EvidenceCache | None = None,
    verification_cache: VerificationCache | None = None,
    clock: Callable[[], float] = time.perf_counter,
    *,
    retrieval: RetrievalSettings | None = None,
) -> CaseRun:
    """Run one case. A failure is recorded on the case; it never stops the run."""
    resolution = _resolve(case)
    recorder = UsageRecorder(client)
    evidence: ClaimEvidence | None = None
    verification: ClaimVerification | None = None
    issues = 0
    error: CaseError | None = None
    predicted: PredictedLabel
    start = clock()

    if case.claim.claim_type not in PIPELINE_CLAIM_TYPES:
        predicted, detail = "not_checked", "claim type not supported by the pipeline"
    else:
        claim = Claim(
            id=CLAIM_ID,
            place_name=case.claim.place_name,
            claim_type=case.claim.claim_type,  # a pipeline type, checked above
            original_excerpt=case.claim.original_excerpt,
            normalized_statement=case.claim.normalized_statement,
            scope=case.claim.scope,
        )
        try:
            if retrieval is None:
                records, found_issues = extract_evidence(
                    [claim], _pages(case, loaded), recorder, evidence_cache
                )
            else:
                records, found_issues = extract_evidence_retrieved(
                    [claim], _pages(case, loaded), recorder, evidence_cache, settings=retrieval
                )
            evidence, issues = records[0], len(found_issues)
            verification = verify_claims([claim], records, recorder, verification_cache)[0]
            predicted = _label(verification)
            detail = _detail(evidence, verification)
        # One broken case must not stop the run; it counts as a case without a verdict.
        except Exception as exc:
            error = CaseError(type=type(exc).__name__, message=str(exc))
            predicted, detail = "error", f"{type(exc).__name__} while running the pipeline"

    duration = clock() - start
    return CaseRun(
        case_id=case.id,
        review_status=case.review.status,
        detail=detail,
        place_resolution=resolution,
        evidence=evidence,
        evidence_issues=issues,
        verification=verification,
        error=error,
        score=score_case(
            case,
            loaded,
            predicted=predicted,
            evidence=evidence,
            verification=verification,
            resolution=resolution.outcome if resolution else None,
            llm_calls=recorder.calls,
            input_tokens=recorder.input_tokens,
            output_tokens=recorder.output_tokens,
            duration_seconds=round(duration, 3),
        ),
    )


def score_case(
    case: VerificationCase,
    loaded: LoadedVerificationDataset,
    *,
    predicted: PredictedLabel,
    evidence: ClaimEvidence | None,
    verification: ClaimVerification | None,
    resolution: ResolutionOutcome | None = None,
    llm_calls: int = 0,
    input_tokens: int = 0,
    output_tokens: int = 0,
    duration_seconds: float = 0.0,
) -> CaseScore:
    """Compare one prediction with the case's ground truth."""
    assert case.expected.verdict is not None  # incomplete cases are never scored
    quotes = [item.quote for item in case.expected.evidence]
    retrieved = [item.content_excerpt for item in evidence.evidence] if evidence else []
    by_id = {item.id: item.content_excerpt for item in evidence.evidence} if evidence else {}
    cited = [by_id[i] for i in verification.evidence_ids if i in by_id] if verification else []
    sources = [loaded.snapshots[i] for i in case.place.source_ids]

    checked = case.claim.claim_type in PIPELINE_CLAIM_TYPES
    retrieval_match = None
    if quotes and checked:
        retrieval_match = any(excerpt_matches(e, quotes) for e in retrieved)
    citation_match = None
    if quotes and predicted in ("supported", "contradicted"):
        citation_match = any(excerpt_matches(e, quotes) for e in cited)

    return CaseScore(
        case_id=case.id,
        categories=list(case.categories),
        expected=case.expected.verdict,
        predicted=predicted,
        retrieval_match=retrieval_match,
        citation_match=citation_match,
        cited_excerpts=len(cited),
        cited_excerpts_in_source=sum(
            any(find_excerpt(text, e) is not None for text in sources) for e in cited
        ),
        resolution=resolution,
        llm_calls=llm_calls,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        duration_seconds=duration_seconds,
    )


def _resolve(case: VerificationCase) -> ResolutionRecord | None:
    check = case.place.resolution
    if check is None:
        return None
    # Resolution reads only the place name and claim id; the claim type is irrelevant,
    # so a placeholder keeps unsupported types (e.g. admission_pricing) checkable.
    claim = Claim.model_construct(
        id=CLAIM_ID,
        place_name=case.claim.place_name,
        claim_type="opening_hours",
        original_excerpt=case.claim.original_excerpt,
        normalized_statement=case.claim.normalized_statement,
        scope=[],
    )
    search = FakePlaceSearch({case.claim.place_name: list(check.candidates)})
    extraction = ExtractionResult(claims=[claim], skipped=[])
    result = resolve_places(extraction, case.input.destination, search)[0]
    chosen = f"{result.place.provider}:{result.place.provider_id}" if result.place else None
    outcome: ResolutionOutcome
    if chosen is None:
        outcome = "needs_confirmation"
    elif chosen in check.correct_candidate_ids:
        outcome = "auto_correct"
    else:
        outcome = "auto_wrong"
    return ResolutionRecord(
        status=result.status, reason=result.reason, chosen_candidate_id=chosen, outcome=outcome
    )


def _pages(case: VerificationCase, loaded: LoadedVerificationDataset) -> list[SourcePage]:
    """The case's snapshots as fetched official pages, in order."""
    pages = []
    for source_id in case.place.source_ids:
        source = loaded.source(source_id)
        url = str(source.url)
        pages.append(
            SourcePage(
                status="fetched",
                requested_url=url,
                final_url=url,
                title=source.title,
                text=loaded.snapshots[source_id],
                fetched_at=source.retrieved_at,
                place_name=case.claim.place_name,
                place_id=None,
                claim_ids=[CLAIM_ID],
                website=url,
            )
        )
    return pages


def _label(verification: ClaimVerification) -> PredictedLabel:
    if verification.status == "completed":
        assert verification.verdict is not None
        return verification.verdict
    return "not_verified" if verification.status == "not_verified" else "failed"


def _detail(evidence: ClaimEvidence, verification: ClaimVerification) -> str:
    parts = [f"evidence {evidence.status}"]
    if evidence.reason:
        parts.append(f"({evidence.reason})")
    parts.append(f"; verification {verification.status}")
    if verification.reason:
        parts.append(f"({verification.reason})")
    return " ".join(parts).replace(" ;", ";")


def limitations(config: RunConfig, provisional: bool) -> list[str]:
    """Caveats printed with every report; they are part of the result."""
    items = [
        "Ground truth is relative to frozen official-page snapshots: it says what a "
        "correct checker should conclude from that text, not what is true today.",
        "Claims are given, not extracted: claim extraction is evaluated separately "
        "(roamly-eval with extraction_eval_v1).",
        "Human place confirmation is represented by the confirmed place recorded in the "
        "dataset; the automatic resolution step is measured separately.",
        (
            "The pipeline reads one official page per claim (the first source)."
            if config.retrieval is None
            else f"Multi-page retrieval: BM25 over the chunks of all of the case's "
            f"snapshots, top {config.retrieval.top_k}. The snapshots are homepages, so "
            "discovery of linked pages is not exercised by this dataset."
        ),
        "Each claim is verified on its own; in the app, evidence extraction sees all of "
        "a page's claims in one call, which can give slightly different results.",
        "The dataset is small and drawn from three Porto venues with Portuguese pages; "
        "per-category numbers rest on very few cases.",
        "Latency covers evidence extraction and verification on local snapshots only "
        "(no page fetching or place search), and only cases with LLM calls.",
    ]
    if config.cache_enabled:
        items.append(
            "The LLM cache was enabled: cached cases make no call, have no token usage, "
            "and are left out of the latency figures."
        )
    if provisional:
        items.insert(
            0,
            "PROVISIONAL: unreviewed (pending_review) ground truth was included. These "
            "numbers are not a baseline.",
        )
    return items


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- Files ------------------------------------------------------------------------


def save_eval_run(run: VerificationEvalRun, path: Path, *, overwrite: bool = False) -> None:
    try:
        write_json_file(path, run.model_dump_json(indent=2), overwrite=overwrite)
    except FileExistsError as exc:
        raise RunFileError(f"Run file already exists: {path}") from exc


def load_eval_run(path: Path) -> VerificationEvalRun:
    """Read and validate a saved run. Never calls an LLM."""
    try:
        content = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise RunFileError(f"Run file not found: {path}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise RunFileError(f"Cannot read run file {path}: {exc}") from exc
    try:
        return VerificationEvalRun.model_validate_json(content)
    except ValidationError as exc:
        raise RunFileError(f"Invalid run file {path}:\n{format_validation_error(exc)}") from exc
