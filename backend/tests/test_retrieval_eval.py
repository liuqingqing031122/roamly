"""Offline retrieval evaluation and the multi-page option of the verification run."""

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import pytest
from verification_eval_support import (
    ScriptedClient,
    case,
    evidence_output,
    source,
    verdict_output,
    write_dataset,
)

from roamly.chunking import ChunkSettings
from roamly.evaluation.git_info import GitInfo
from roamly.evaluation.retrieval_eval import (
    contains_quote,
    evaluate_retrieval,
    render_retrieval_markdown,
)
from roamly.evaluation.verification_cli import EXIT_ERROR, main
from roamly.evaluation.verification_dataset import load_verification_dataset
from roamly.evaluation.verification_report import render_markdown
from roamly.evaluation.verification_runner import planned_llm_calls, run_verification_evaluation
from roamly.retrieval import RetrievalSettings

NOW = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)
LONG = "\n".join(
    [
        "Harbour Museum",
        "A museum about the harbour, its ships, its workers, and the history of the old port.",
        "Shop",
        "Books, posters, and model ships for every age, with a new collection each season.",
        "Opening hours",
        "Open daily, 09:00 - 18:00",
        "Customer service: Monday to Friday, 10:00 - 16:00",
        "Tickets",
        "Adults: 12 EUR",
        "News",
        "A new exhibition about lighthouses opens in the spring, with a series of talks.",
    ]
)
HOURS = "Open daily, 09:00 - 18:00"
PRICE = "Adults: 12 EUR"
SMALL = RetrievalSettings(chunking=ChunkSettings(target_chars=100, max_chars=200))
TOP_1 = SMALL.model_copy(update={"top_k": 1})


def dataset(tmp_path: Path, cases: list[dict]) -> Path:
    digest = hashlib.sha256(LONG.encode()).hexdigest()
    return write_dataset(
        tmp_path, cases, sources=[source(sha256=digest)], texts={"museum-home": LONG}
    )


def quote(text: str) -> list[dict]:
    return [{"source_id": "museum-home", "quote": text}]


def price_case(case_id: str = "case-2", **kwargs: object) -> dict:
    data = case(case_id, claim_type="admission_pricing", evidence=quote(PRICE), **kwargs)  # type: ignore[arg-type]
    data["claim"]["normalized_statement"] = "Admission for adults costs 12 EUR."
    data["categories"] = ["admission_pricing"]
    return data


def test_hits_ranks_and_context_size(tmp_path: Path) -> None:
    path = dataset(
        tmp_path,
        [
            case("case-1", evidence=quote(HOURS)),
            price_case(),
            case("case-3", verdict="insufficient_evidence"),
        ],
    )
    result = evaluate_retrieval(load_verification_dataset(path), settings=SMALL, now=NOW)

    assert [c.case_id for c in result.cases] == ["case-1", "case-2"]
    assert result.cases_without_quotes == ["case-3"]
    assert result.provisional is False
    assert result.chunk_integrity.value == 1.0
    by_variant = {v.variant: v for v in result.variants}
    assert by_variant["single_page"].hit_at[1].value == 1.0
    assert by_variant["single_page"].mean_context_chars[5] == len(LONG)
    expanded = by_variant["bm25_expanded"]
    assert expanded.hit_at[5].value == 1.0
    assert expanded.mean_context_chars[1] is not None
    assert expanded.mean_context_chars[1] < len(LONG)
    for c in result.cases:
        assert c.chunks_indexed > 1
        assert c.first_hit_rank["single_page"] == 1


def test_pending_cases_need_the_flag_and_make_the_result_provisional(tmp_path: Path) -> None:
    path = dataset(tmp_path, [case("case-1", evidence=quote(HOURS), status="pending_review")])
    loaded = load_verification_dataset(path)

    assert evaluate_retrieval(loaded, settings=SMALL).cases == []
    result = evaluate_retrieval(loaded, include_pending=True, settings=SMALL)
    assert result.provisional is True
    assert "PROVISIONAL" in render_retrieval_markdown(result)


def test_quote_split_by_chunking_is_counted(tmp_path: Path) -> None:
    across = "Tickets\nAdults: 12 EUR\nNews\nA new exhibition"
    path = dataset(tmp_path, [case("case-1", evidence=quote(across))])
    tiny = RetrievalSettings(chunking=ChunkSettings(target_chars=100, max_chars=100))

    result = evaluate_retrieval(load_verification_dataset(path), settings=tiny)

    assert result.chunk_integrity.numerator == 0
    [only] = result.cases
    assert only.first_hit_rank["bm25_expanded"] is None  # can never be retrieved whole


def test_contains_quote_ignores_whitespace_runs() -> None:
    assert contains_quote("Open daily,\n09:00 - 18:00 and more", [HOURS])
    assert not contains_quote("Open daily", [HOURS])
    assert not contains_quote("anything", ["   "])


def test_retrieval_command_is_offline(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = dataset(tmp_path, [case("case-1", evidence=quote(HOURS))])

    def no_client() -> ScriptedClient:
        raise AssertionError("no LLM client may be created")

    out = tmp_path / "out"
    assert main(["retrieval", str(path), "--output-dir", str(out), "--k", "1"], no_client) == 0
    printed = capsys.readouterr().out
    assert "hit@1" in printed and "not verdict accuracy" in printed
    assert len(list(out.glob("retrieval__*.json"))) == 1
    assert len(list(out.glob("retrieval__*.md"))) == 1


def test_retrieval_command_needs_reviewed_cases(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = dataset(tmp_path, [case("case-1", evidence=quote(HOURS), status="pending_review")])

    assert main(["retrieval", str(path), "--output-dir", str(tmp_path)]) == EXIT_ERROR
    assert "--include-pending" in capsys.readouterr().err


# --- Verification run with multi-page retrieval -------------------------------------


def test_multi_page_run_records_settings_and_retrieval(tmp_path: Path) -> None:
    path = dataset(tmp_path, [case("case-1", evidence=quote(HOURS))])
    loaded = load_verification_dataset(path)
    client = ScriptedClient([evidence_output(HOURS), verdict_output("supported", "claim-1-ev-1")])

    run = run_verification_evaluation(
        loaded,
        client,
        model_settings=client.settings,
        retrieval=TOP_1,
        now=lambda: NOW,
        git_info=lambda: GitInfo(commit="abc", dirty=False),
    )

    assert run.config.retrieval == TOP_1
    assert run.run_id == "test_verification__0.0.1__multi-page__20261208T120000Z"
    [case_run] = run.cases
    assert case_run.score.predicted == "supported" and case_run.score.retrieval_match
    assert case_run.evidence is not None and case_run.evidence.retrieval is not None
    # Only the retrieved chunks are sent, not the whole snapshot.
    prompt = client.calls[0][1]
    assert HOURS in prompt and "lighthouses" not in prompt
    report = render_markdown(run)
    assert "multi-page bm25, top 1, with query expansion" in report
    assert any("Multi-page retrieval" in item for item in run.limitations)
    assert planned_llm_calls([loaded.dataset.cases[0]], loaded, SMALL) == 2


def test_run_command_offers_multi_page(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = dataset(tmp_path, [case("case-1", evidence=quote(HOURS))])
    client = ScriptedClient([evidence_output(HOURS), verdict_output("supported", "claim-1-ev-1")])
    args = ["run", str(path), "--yes", "--no-cache", "--output-dir", str(tmp_path / "o")]

    assert main([*args, "--retrieval", "multi-page", "--top-k", "2"], lambda: client) == 0
    assert "up to 2 LLM calls" in capsys.readouterr().err
    [saved] = (tmp_path / "o").glob("*.json")
    assert "multi-page" in saved.name
