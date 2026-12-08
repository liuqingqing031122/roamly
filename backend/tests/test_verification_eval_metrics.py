import pytest

from roamly.evaluation.verification_metrics import (
    CaseScore,
    Ratio,
    compute_metrics,
    excerpt_matches,
)


def score(case_id: str, expected: str, predicted: str, **fields: object) -> CaseScore:
    return CaseScore(
        case_id=case_id,
        categories=fields.pop("categories", ["opening_hours"]),  # type: ignore[arg-type]
        expected=expected,  # type: ignore[arg-type]
        predicted=predicted,  # type: ignore[arg-type]
        **fields,  # type: ignore[arg-type]
    )


SCORES = [
    score("a", "supported", "supported"),
    score("b", "supported", "insufficient_evidence"),
    score("c", "contradicted", "contradicted"),
    score("d", "contradicted", "supported"),
    score("e", "insufficient_evidence", "insufficient_evidence"),
    score("f", "contradicted", "not_checked", categories=["admission_pricing"]),
    score("g", "supported", "failed"),
]


def test_ratio_is_none_without_a_denominator() -> None:
    assert Ratio.of(0, 0).value is None
    assert Ratio.of(1, 3).value == 0.3333


def test_accuracy_counts_missing_verdicts_as_wrong() -> None:
    m = compute_metrics(SCORES)

    assert m.scored_cases == 7
    assert (m.accuracy.numerator, m.accuracy.denominator) == (3, 7)
    assert (m.verdict_rate.numerator, m.verdict_rate.denominator) == (5, 7)
    assert (m.selective_accuracy.numerator, m.selective_accuracy.denominator) == (3, 5)


def test_confusion_matrix_has_fixed_columns() -> None:
    m = compute_metrics(SCORES)

    assert m.confusion == {
        "supported": {
            "supported": 1,
            "contradicted": 0,
            "insufficient_evidence": 1,
            "no_verdict": 1,
        },
        "contradicted": {
            "supported": 1,
            "contradicted": 1,
            "insufficient_evidence": 0,
            "no_verdict": 1,
        },
        "insufficient_evidence": {
            "supported": 0,
            "contradicted": 0,
            "insufficient_evidence": 1,
            "no_verdict": 0,
        },
    }
    assert m.no_verdict_breakdown == {"not_checked": 1, "not_verified": 0, "failed": 1, "error": 0}


def test_unable_to_verify_includes_insufficient_evidence_and_no_verdict() -> None:
    m = compute_metrics(SCORES)

    assert (m.unable_to_verify_rate.numerator, m.unable_to_verify_rate.denominator) == (4, 7)
    assert m.unable_to_verify_breakdown["insufficient_evidence"] == 2


def test_per_label_precision_and_recall() -> None:
    m = compute_metrics(SCORES)

    supported = m.per_label["supported"]
    assert (supported.precision.numerator, supported.precision.denominator) == (1, 2)
    assert (supported.recall.numerator, supported.recall.denominator) == (1, 3)
    contradicted = m.per_label["contradicted"]
    assert (contradicted.recall.numerator, contradicted.recall.denominator) == (1, 3)


def test_by_category() -> None:
    m = compute_metrics(SCORES)

    assert m.by_category["opening_hours"].accuracy.denominator == 6
    assert m.by_category["admission_pricing"].accuracy.value == 0.0


def test_no_scores_gives_no_numbers() -> None:
    m = compute_metrics([])

    assert m.accuracy.value is None
    assert m.selective_accuracy.value is None
    assert m.evidence.citation_validity.value is None
    assert m.usage.latency.mean_seconds is None
    assert m.usage.cost is None


def test_evidence_metrics_skip_cases_without_ground_truth() -> None:
    scores = [
        score(
            "a",
            "supported",
            "supported",
            retrieval_match=True,
            citation_match=True,
            cited_excerpts=2,
            cited_excerpts_in_source=2,
        ),
        score("b", "contradicted", "insufficient_evidence", retrieval_match=False),
        score("c", "insufficient_evidence", "insufficient_evidence"),  # no quotes
        score(
            "d",
            "supported",
            "contradicted",
            retrieval_match=True,
            citation_match=False,
            cited_excerpts=1,
            cited_excerpts_in_source=0,
        ),
    ]
    e = compute_metrics(scores).evidence

    assert (e.retrieval_recall.numerator, e.retrieval_recall.denominator) == (2, 3)
    assert (e.citation_support.numerator, e.citation_support.denominator) == (1, 2)
    assert (e.citation_validity.numerator, e.citation_validity.denominator) == (2, 3)


def test_place_resolution_counts() -> None:
    scores = [
        score("a", "supported", "supported", resolution="auto_correct"),
        score("b", "supported", "supported", resolution="needs_confirmation"),
        score("c", "supported", "supported", resolution="auto_wrong"),
        score("d", "supported", "supported"),
    ]
    r = compute_metrics(scores).place_resolution

    assert (r.checked, r.auto_correct, r.auto_wrong, r.needs_confirmation) == (3, 1, 1, 1)


def test_usage_latency_ignores_cases_without_llm_calls() -> None:
    scores = [
        score(
            "a",
            "supported",
            "supported",
            llm_calls=2,
            input_tokens=1000,
            output_tokens=100,
            duration_seconds=2.0,
        ),
        score(
            "b",
            "supported",
            "supported",
            llm_calls=2,
            input_tokens=500,
            output_tokens=50,
            duration_seconds=4.0,
        ),
        score("c", "supported", "supported", llm_calls=0, duration_seconds=0.01),
        score("d", "supported", "not_checked", llm_calls=0),
    ]
    u = compute_metrics(scores).usage

    assert (u.llm_calls, u.cases_without_llm_calls) == (4, 2)
    assert (u.input_tokens, u.output_tokens) == (1500, 150)
    assert (u.latency.cases, u.latency.mean_seconds, u.latency.max_seconds) == (2, 3.0, 4.0)


def test_cost_only_with_both_prices() -> None:
    scores = [
        score(
            "a",
            "supported",
            "supported",
            llm_calls=1,
            input_tokens=2_000_000,
            output_tokens=1_000_000,
        )
    ]

    cost = compute_metrics(scores, input_price=0.5, output_price=2.0).usage.cost
    assert cost is not None and cost.estimated_usd == 3.0
    with pytest.raises(ValueError, match="both token prices"):
        compute_metrics(scores, input_price=0.5)


@pytest.mark.parametrize(
    ("excerpt", "quotes", "expected"),
    [
        ("Open daily, 09:00 - 18:00", ["Open daily, 09:00 - 18:00"], True),
        ("Open daily,\n09:00 - 18:00", ["Open daily, 09:00 - 18:00"], True),
        ("09:00 - 18:00", ["Opening hours\nOpen daily, 09:00 - 18:00"], True),
        ("Opening hours\nOpen daily, 09:00 - 18:00", ["Open daily, 09:00 - 18:00"], True),
        ("Tickets: 12 EUR", ["Open daily, 09:00 - 18:00"], False),
        ("   ", ["Open daily"], False),
        ("Open daily", [], False),
    ],
)
def test_excerpt_matching(excerpt: str, quotes: list[str], expected: bool) -> None:
    assert excerpt_matches(excerpt, quotes) is expected
