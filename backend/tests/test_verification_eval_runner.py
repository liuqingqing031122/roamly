from datetime import UTC, datetime
from pathlib import Path

import pytest
from verification_eval_support import (
    HOURS,
    SNAPSHOT,
    ScriptedClient,
    api_error,
    candidate,
    case,
    evidence_output,
    verdict_output,
    write_dataset,
)

from roamly.evaluation.git_info import GitInfo
from roamly.evaluation.predictions import RunFileError
from roamly.evaluation.verification_dataset import load_verification_dataset
from roamly.evaluation.verification_runner import (
    load_eval_run,
    planned_llm_calls,
    run_verification_evaluation,
    save_eval_run,
    select_cases,
)

NOW = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)


def run(path: Path, client: ScriptedClient, **kwargs):  # type: ignore[no-untyped-def]
    ticks = iter(range(1000))
    return run_verification_evaluation(
        load_verification_dataset(path),
        client,
        model_settings=client.settings,
        now=lambda: NOW,
        git_info=lambda: GitInfo(commit="abc123", dirty=False),
        clock=lambda: float(next(ticks)),
        **kwargs,
    )


def test_supported_case_runs_the_pipeline_on_the_snapshot(tmp_path: Path) -> None:
    client = ScriptedClient([evidence_output(HOURS), verdict_output("supported", "claim-1-ev-1")])
    result = run(write_dataset(tmp_path, [case()]), client)

    [case_run] = result.cases
    s = case_run.score
    assert (s.expected, s.predicted, s.correct) == ("supported", "supported", True)
    assert (s.retrieval_match, s.citation_match) == (True, True)
    assert (s.cited_excerpts, s.cited_excerpts_in_source) == (1, 1)
    assert (s.llm_calls, s.input_tokens, s.output_tokens) == (2, 200, 40)
    assert s.duration_seconds == 1.0
    # The evidence call reads the frozen snapshot; nothing is fetched.
    assert [name for name, _ in client.calls] == ["ExtractedEvidenceList", "LLMVerification"]
    assert "Customer service: Monday to Friday" in client.calls[0][1]
    assert (
        case_run.evidence is not None
        and str(case_run.evidence.source_url) == "https://museum.example/"
    )
    assert result.metrics.accuracy.value == 1.0
    assert result.provisional is False
    assert result.config.git_commit == "abc123"
    assert result.config.model_settings == {"provider": "fake", "model": "fake-1"}
    assert result.run_id == "test_verification__0.0.1__20261208T120000Z"


def test_wrong_citation_is_measured(tmp_path: Path) -> None:
    client = ScriptedClient(
        [
            evidence_output("Customer service: Monday to Friday, 10:00 - 16:00"),
            verdict_output("contradicted", "claim-1-ev-1"),
        ]
    )
    s = run(write_dataset(tmp_path, [case()]), client).cases[0].score

    assert (s.predicted, s.correct) == ("contradicted", False)
    assert (s.retrieval_match, s.citation_match) == (False, False)
    assert s.cited_excerpts_in_source == 1


def test_unsupported_claim_type_is_not_checked_and_costs_nothing(tmp_path: Path) -> None:
    client = ScriptedClient([])
    data = case(claim_type="admission_pricing", categories=["admission_pricing"])
    result = run(write_dataset(tmp_path, [data]), client)

    s = result.cases[0].score
    assert (s.predicted, s.llm_calls, s.retrieval_match) == ("not_checked", 0, None)
    assert result.cases[0].detail == "claim type not supported by the pipeline"
    assert client.calls == []


def test_no_evidence_found_gives_insufficient_evidence_without_a_verification_call(
    tmp_path: Path,
) -> None:
    client = ScriptedClient([evidence_output()])
    s = run(write_dataset(tmp_path, [case(verdict="insufficient_evidence")]), client).cases[0].score

    assert (s.predicted, s.correct, s.llm_calls) == ("insufficient_evidence", True, 1)


def test_llm_failures_are_cases_without_a_verdict(tmp_path: Path) -> None:
    path = write_dataset(tmp_path, [case("a"), case("b")])
    client = ScriptedClient([api_error(), evidence_output(HOURS), api_error()])
    result = run(path, client)

    a, b = result.cases
    assert a.score.predicted == "not_verified"  # evidence extraction failed
    assert b.score.predicted == "failed"  # verification failed
    assert b.verification is not None and "LLM call failed" in (b.verification.error or "")
    assert result.metrics.accuracy.value == 0.0
    assert result.metrics.no_verdict_breakdown["failed"] == 1


def test_unexpected_exception_is_recorded_and_the_run_continues(tmp_path: Path) -> None:
    path = write_dataset(tmp_path, [case("a"), case("b")])
    client = ScriptedClient(
        [RuntimeError("boom"), evidence_output(HOURS), verdict_output("supported", "claim-1-ev-1")]
    )
    result = run(path, client)

    a, b = result.cases
    assert a.score.predicted == "error"
    assert a.error is not None and (a.error.type, a.error.message) == ("RuntimeError", "boom")
    assert b.score.predicted == "supported"


def test_pending_cases_are_excluded_unless_requested(tmp_path: Path) -> None:
    path = write_dataset(
        tmp_path,
        [
            case("reviewed"),
            case("pending", status="pending_review"),
            case("draft", status="pending_review", verdict=None),
            case("rejected", status="rejected"),
        ],
    )
    loaded = load_verification_dataset(path)

    cases, excluded = select_cases(loaded)
    assert [c.id for c in cases] == ["reviewed"]
    assert (excluded.pending_review, excluded.incomplete, excluded.rejected) == (
        ["pending"],
        ["draft"],
        ["rejected"],
    )

    cases, excluded = select_cases(loaded, include_pending=True)
    assert [c.id for c in cases] == ["reviewed", "pending"]
    assert excluded.incomplete == ["draft"]


def test_including_pending_cases_makes_the_run_provisional(tmp_path: Path) -> None:
    path = write_dataset(tmp_path, [case("pending", status="pending_review")])
    client = ScriptedClient([evidence_output(HOURS), verdict_output("supported", "claim-1-ev-1")])
    result = run(path, client, include_pending=True)

    assert result.provisional is True
    assert result.limitations[0].startswith("PROVISIONAL")
    assert result.dataset.pending_review == 1


def test_explicit_case_selection(tmp_path: Path) -> None:
    loaded = load_verification_dataset(
        write_dataset(tmp_path, [case("a"), case("b"), case("p", status="pending_review")])
    )

    cases, excluded = select_cases(loaded, case_ids=["b"])
    assert [c.id for c in cases] == ["b"]
    assert excluded.not_selected == ["a", "p"]
    with pytest.raises(ValueError, match="Unknown case ids: zzz"):
        select_cases(loaded, case_ids=["zzz"])
    with pytest.raises(ValueError, match="cannot be scored: pending review"):
        select_cases(loaded, case_ids=["p"])


def test_place_resolution_is_replayed_offline(tmp_path: Path) -> None:
    exact = {
        "candidates": [candidate("node/1")],
        "correct_candidate_ids": ["nominatim:node/1"],
        "origin": "t",
    }
    alias = {
        "candidates": [candidate("node/2", name="Museu do Porto")],
        "correct_candidate_ids": ["nominatim:node/2"],
        "origin": "t",
    }
    wrong = {"candidates": [candidate("node/3")], "correct_candidate_ids": [], "origin": "t"}
    path = write_dataset(
        tmp_path,
        [
            case("exact", resolution=exact, claim_type="admission_pricing"),
            case("alias", resolution=alias, claim_type="admission_pricing"),
            case("wrong", resolution=wrong, claim_type="admission_pricing"),
        ],
    )
    result = run(path, ScriptedClient([]))

    records = {c.case_id: c.place_resolution for c in result.cases}
    assert records["exact"] is not None and records["exact"].outcome == "auto_correct"
    assert records["alias"] is not None and records["alias"].outcome == "needs_confirmation"
    assert records["alias"].reason == "no_match"
    assert records["wrong"] is not None and records["wrong"].outcome == "auto_wrong"
    r = result.metrics.place_resolution
    assert (r.checked, r.auto_correct, r.auto_wrong, r.needs_confirmation) == (3, 1, 1, 1)


def test_planned_llm_calls(tmp_path: Path) -> None:
    loaded = load_verification_dataset(
        write_dataset(tmp_path, [case("a"), case("b", claim_type="admission_pricing")])
    )
    assert planned_llm_calls(loaded.dataset.cases, loaded) == 2


def test_prices_must_come_in_pairs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="both token prices"):
        run(write_dataset(tmp_path, [case()]), ScriptedClient([]), input_price=1.0)


def test_run_file_round_trip(tmp_path: Path) -> None:
    client = ScriptedClient([evidence_output(HOURS), verdict_output("supported", "claim-1-ev-1")])
    result = run(write_dataset(tmp_path, [case()]), client)
    path = tmp_path / "runs" / "run.json"

    save_eval_run(result, path)
    assert load_eval_run(path) == result
    with pytest.raises(RunFileError, match="already exists"):
        save_eval_run(result, path)
    path.write_text("{}")
    with pytest.raises(RunFileError, match="Invalid run file"):
        load_eval_run(path)


def test_snapshot_text_reaches_the_pipeline_unchanged(tmp_path: Path) -> None:
    client = ScriptedClient([evidence_output(HOURS), verdict_output("supported", "claim-1-ev-1")])
    run(write_dataset(tmp_path, [case()]), client)
    assert SNAPSHOT.strip() in client.calls[0][1]
