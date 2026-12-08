"""Metrics for the verification evaluation (Phase 0). Pure functions, no I/O.

Each scored case is reduced to a `CaseScore`; `compute_metrics` aggregates them.
Every ratio keeps its numerator and denominator, and its value is None when the
denominator is 0, so a report never shows a number that was not measured.

Definitions (see `docs/verification_evaluation.md` §5):

- Predicted label: the verdict, or why there is none: `not_checked` (claim type the
  pipeline does not support), `not_verified` (no evidence could be checked), `failed`
  (the verification LLM step failed), `error` (the case raised an exception).
- Accuracy: predicted label == expected verdict, over all scored cases; a case
  without a verdict counts as wrong.
- Verdict rate (coverage): cases with any verdict / scored cases.
- Selective accuracy: correct / cases with a verdict.
- Unable-to-verify rate: cases predicted `insufficient_evidence` or without a verdict.
- Evidence retrieval recall: among cases with ground-truth quotes, those where any
  retrieved excerpt matches a quote.
- Citation support: among `supported`/`contradicted` predictions on cases with
  ground-truth quotes, those where a cited excerpt matches a quote.
- Citation validity: cited excerpts that occur in the case's source snapshots.

An excerpt "matches" a quote when, after collapsing whitespace, one contains the other.
"""

import statistics
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict

from roamly.verification import FactVerdict

NoVerdict = Literal["not_checked", "not_verified", "failed", "error"]
PredictedLabel = Literal[FactVerdict, NoVerdict]
VERDICT_LABELS: tuple[str, ...] = get_args(FactVerdict)
NO_VERDICT_LABELS: tuple[str, ...] = get_args(NoVerdict)
# Confusion matrix columns: the three verdicts, and every outcome without one.
MATRIX_COLUMNS: tuple[str, ...] = (*VERDICT_LABELS, "no_verdict")

ResolutionOutcome = Literal["auto_correct", "auto_wrong", "needs_confirmation"]


class _MetricsModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CaseScore(_MetricsModel):
    """Everything the metrics need from one scored case."""

    case_id: str
    categories: list[str]
    expected: FactVerdict
    predicted: PredictedLabel
    # None when the case has no ground-truth quotes (nothing to compare with).
    retrieval_match: bool | None = None
    # None without ground-truth quotes, or when the prediction is not supported or
    # contradicted (nothing is claimed to be shown by the citation).
    citation_match: bool | None = None
    cited_excerpts: int = 0
    cited_excerpts_in_source: int = 0
    resolution: ResolutionOutcome | None = None
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    duration_seconds: float = 0.0

    @property
    def correct(self) -> bool:
        return self.predicted == self.expected

    @property
    def has_verdict(self) -> bool:
        return self.predicted in VERDICT_LABELS


class Ratio(_MetricsModel):
    numerator: int
    denominator: int
    value: float | None

    @classmethod
    def of(cls, numerator: int, denominator: int) -> "Ratio":
        value = round(numerator / denominator, 4) if denominator else None
        return cls(numerator=numerator, denominator=denominator, value=value)


class LabelMetrics(_MetricsModel):
    precision: Ratio
    recall: Ratio


class CategoryMetrics(_MetricsModel):
    accuracy: Ratio


class EvidenceMetrics(_MetricsModel):
    retrieval_recall: Ratio
    citation_support: Ratio
    citation_validity: Ratio


class ResolutionMetrics(_MetricsModel):
    checked: int
    auto_correct: int
    auto_wrong: int
    needs_confirmation: int


class LatencyMetrics(_MetricsModel):
    # Only cases that made at least one LLM call; cache hits would distort the times.
    cases: int
    mean_seconds: float | None
    median_seconds: float | None
    max_seconds: float | None


class CostEstimate(_MetricsModel):
    input_usd_per_million_tokens: float
    output_usd_per_million_tokens: float
    estimated_usd: float


class UsageMetrics(_MetricsModel):
    llm_calls: int
    cases_without_llm_calls: int
    input_tokens: int
    output_tokens: int
    latency: LatencyMetrics
    # None unless prices were given: they are not read from anywhere automatically.
    cost: CostEstimate | None


class VerificationMetrics(_MetricsModel):
    scored_cases: int
    accuracy: Ratio
    verdict_rate: Ratio
    selective_accuracy: Ratio
    unable_to_verify_rate: Ratio
    unable_to_verify_breakdown: dict[str, int]
    # confusion[expected][column], columns as in MATRIX_COLUMNS.
    confusion: dict[str, dict[str, int]]
    no_verdict_breakdown: dict[str, int]
    per_label: dict[str, LabelMetrics]
    by_category: dict[str, CategoryMetrics]
    evidence: EvidenceMetrics
    place_resolution: ResolutionMetrics
    usage: UsageMetrics


def normalize_space(text: str) -> str:
    return " ".join(text.split())


def excerpt_matches(excerpt: str, quotes: Iterable[str]) -> bool:
    """True if the excerpt contains a quote or lies within one (whitespace-insensitive)."""
    a = normalize_space(excerpt)
    if not a:
        return False
    for quote in quotes:
        b = normalize_space(quote)
        if b and (b in a or a in b):
            return True
    return False


def compute_metrics(
    scores: Sequence[CaseScore],
    *,
    input_price: float | None = None,
    output_price: float | None = None,
) -> VerificationMetrics:
    """Aggregate case scores. Prices are USD per million tokens; both or neither."""
    if (input_price is None) != (output_price is None):
        raise ValueError("Give both token prices or neither")
    n = len(scores)
    with_verdict = [s for s in scores if s.has_verdict]
    correct = sum(s.correct for s in scores)

    confusion = {label: dict.fromkeys(MATRIX_COLUMNS, 0) for label in VERDICT_LABELS}
    for s in scores:
        column = s.predicted if s.has_verdict else "no_verdict"
        confusion[s.expected][column] += 1

    predicted = Counter(s.predicted for s in scores)
    unable = {label: predicted[label] for label in ("insufficient_evidence", *NO_VERDICT_LABELS)}

    per_label = {
        label: LabelMetrics(
            precision=Ratio.of(
                sum(s.correct for s in scores if s.predicted == label), predicted[label]
            ),
            recall=Ratio.of(
                sum(s.correct for s in scores if s.expected == label),
                sum(s.expected == label for s in scores),
            ),
        )
        for label in VERDICT_LABELS
    }

    categories = sorted({c for s in scores for c in s.categories})
    by_category = {
        category: CategoryMetrics(
            accuracy=Ratio.of(
                sum(s.correct for s in scores if category in s.categories),
                sum(category in s.categories for s in scores),
            )
        )
        for category in categories
    }

    retrieval = [s.retrieval_match for s in scores if s.retrieval_match is not None]
    citation = [s.citation_match for s in scores if s.citation_match is not None]
    evidence = EvidenceMetrics(
        retrieval_recall=Ratio.of(sum(retrieval), len(retrieval)),
        citation_support=Ratio.of(sum(citation), len(citation)),
        citation_validity=Ratio.of(
            sum(s.cited_excerpts_in_source for s in scores),
            sum(s.cited_excerpts for s in scores),
        ),
    )

    resolution = Counter(s.resolution for s in scores if s.resolution is not None)
    place_resolution = ResolutionMetrics(
        checked=sum(resolution.values()),
        auto_correct=resolution["auto_correct"],
        auto_wrong=resolution["auto_wrong"],
        needs_confirmation=resolution["needs_confirmation"],
    )

    return VerificationMetrics(
        scored_cases=n,
        accuracy=Ratio.of(correct, n),
        verdict_rate=Ratio.of(len(with_verdict), n),
        selective_accuracy=Ratio.of(sum(s.correct for s in with_verdict), len(with_verdict)),
        unable_to_verify_rate=Ratio.of(sum(unable.values()), n),
        unable_to_verify_breakdown=unable,
        confusion=confusion,
        no_verdict_breakdown={label: predicted[label] for label in NO_VERDICT_LABELS},
        per_label=per_label,
        by_category=by_category,
        evidence=evidence,
        place_resolution=place_resolution,
        usage=_usage(scores, input_price, output_price),
    )


def _usage(
    scores: Sequence[CaseScore], input_price: float | None, output_price: float | None
) -> UsageMetrics:
    timed = [s.duration_seconds for s in scores if s.llm_calls > 0]
    input_tokens = sum(s.input_tokens for s in scores)
    output_tokens = sum(s.output_tokens for s in scores)
    cost = None
    if input_price is not None and output_price is not None:
        cost = CostEstimate(
            input_usd_per_million_tokens=input_price,
            output_usd_per_million_tokens=output_price,
            estimated_usd=round(
                (input_tokens * input_price + output_tokens * output_price) / 1_000_000, 6
            ),
        )
    return UsageMetrics(
        llm_calls=sum(s.llm_calls for s in scores),
        cases_without_llm_calls=sum(s.llm_calls == 0 for s in scores),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency=LatencyMetrics(
            cases=len(timed),
            mean_seconds=round(statistics.fmean(timed), 3) if timed else None,
            median_seconds=round(statistics.median(timed), 3) if timed else None,
            max_seconds=round(max(timed), 3) if timed else None,
        ),
        cost=cost,
    )
