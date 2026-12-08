from pathlib import Path

import pytest
from verification_eval_support import HOURS, SNAPSHOT, candidate, case, source, write_dataset

from roamly.evaluation.dataset import DatasetError
from roamly.evaluation.verification_dataset import load_verification_dataset

SHIPPED = Path(__file__).parents[1] / "eval_data" / "verification_v1" / "dataset.json"


def test_valid_dataset_loads_with_snapshots(tmp_path: Path) -> None:
    loaded = load_verification_dataset(write_dataset(tmp_path, [case()]))

    assert loaded.snapshots == {"museum-home": SNAPSHOT}
    assert [c.id for c in loaded.cases_with_status("reviewed")] == ["case-1"]
    assert loaded.incomplete == {}
    assert len(loaded.sha256) == 64


def test_sha256_identifies_the_exact_file(tmp_path: Path) -> None:
    first = load_verification_dataset(write_dataset(tmp_path / "a", [case()]))
    second = load_verification_dataset(write_dataset(tmp_path / "b", [case(rationale="Other.")]))
    assert first.sha256 != second.sha256


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"surprise": 1}, "surprise"),
        ({"categories": []}, "categories"),
        ({"categories": ["opening_hours", "opening_hours"]}, "duplicate categories"),
        ({"claim_type": "weather"}, "claim_type"),
    ],
)
def test_malformed_cases_are_rejected(tmp_path: Path, change: dict, message: str) -> None:
    data = case()
    if "claim_type" in change:
        data["claim"]["claim_type"] = change["claim_type"]
    else:
        data |= change
    with pytest.raises(DatasetError, match=message):
        load_verification_dataset(write_dataset(tmp_path, [data]))


def test_excerpt_must_be_in_the_guide(tmp_path: Path) -> None:
    data = case()
    data["claim"]["original_excerpt"] = "It is open on Mondays."
    with pytest.raises(DatasetError, match="original_excerpt is not in the guide"):
        load_verification_dataset(write_dataset(tmp_path, [data]))


def test_evidence_quote_must_be_in_the_snapshot(tmp_path: Path) -> None:
    data = case(evidence=[{"source_id": "museum-home", "quote": "Open daily, 08:00 - 18:00"}])
    with pytest.raises(DatasetError, match="is not in source museum-home"):
        load_verification_dataset(write_dataset(tmp_path, [data]))


def test_evidence_quote_may_differ_in_whitespace(tmp_path: Path) -> None:
    data = case(
        evidence=[{"source_id": "museum-home", "quote": "Opening hours Open daily,  09:00 - 18:00"}]
    )
    assert load_verification_dataset(write_dataset(tmp_path, [data])).dataset.cases


def test_evidence_must_come_from_the_case_sources(tmp_path: Path) -> None:
    data = case(evidence=[{"source_id": "other", "quote": HOURS}])
    sources = [source(), source("other")]
    path = write_dataset(
        tmp_path, [data], sources=sources, texts={"museum-home": SNAPSHOT, "other": SNAPSHOT}
    )
    with pytest.raises(DatasetError, match="not one of the case's place.source_ids"):
        load_verification_dataset(path)


def test_unknown_and_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="unknown source ids"):
        load_verification_dataset(
            write_dataset(
                tmp_path / "a", [case(source_ids=["nope"], verdict="insufficient_evidence")]
            )
        )
    with pytest.raises(DatasetError, match="duplicate case ids: case-1"):
        load_verification_dataset(write_dataset(tmp_path / "b", [case(), case()]))


def test_changed_or_missing_snapshot_is_rejected(tmp_path: Path) -> None:
    path = write_dataset(tmp_path, [case()])
    (tmp_path / "sources" / "museum-home.txt").write_text(SNAPSHOT + "Closed on Mondays\n")
    with pytest.raises(DatasetError, match="does not match its sha256"):
        load_verification_dataset(path)
    (tmp_path / "sources" / "museum-home.txt").unlink()
    with pytest.raises(DatasetError, match="cannot read snapshot"):
        load_verification_dataset(path)


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"verdict": None}, "no expected verdict"),
        ({"evidence": []}, "needs ground-truth evidence"),
        ({"rationale": " "}, "no rationale"),
    ],
)
def test_reviewed_cases_must_be_complete(tmp_path: Path, change: dict, problem: str) -> None:
    with pytest.raises(DatasetError, match=problem):
        load_verification_dataset(write_dataset(tmp_path, [case(**change)]))


def test_reviewed_cases_need_reviewer_and_date(tmp_path: Path) -> None:
    data = case()
    data["review"] = {"status": "reviewed", "notes": ""}
    with pytest.raises(DatasetError, match="no reviewer; no review date"):
        load_verification_dataset(write_dataset(tmp_path, [data]))


def test_incomplete_pending_cases_are_listed_not_rejected(tmp_path: Path) -> None:
    cases = [
        case("draft-1", status="pending_review", verdict=None, rationale=""),
        case("draft-2", status="pending_review", verdict="contradicted", evidence=[]),
        case("ready", status="pending_review"),
    ]
    loaded = load_verification_dataset(write_dataset(tmp_path, cases))

    assert loaded.incomplete == {
        "draft-1": ["no expected verdict", "no rationale"],
        "draft-2": ["a 'contradicted' verdict needs ground-truth evidence"],
    }


def test_insufficient_evidence_needs_no_quotes(tmp_path: Path) -> None:
    loaded = load_verification_dataset(
        write_dataset(tmp_path, [case(verdict="insufficient_evidence")])
    )
    assert loaded.incomplete == {}


def test_rejected_cases_need_notes(tmp_path: Path) -> None:
    data = case(status="rejected")
    data["review"]["notes"] = ""
    with pytest.raises(DatasetError, match="rejected case needs review notes"):
        load_verification_dataset(write_dataset(tmp_path, [data]))


def test_correct_candidates_must_be_among_the_candidates(tmp_path: Path) -> None:
    resolution = {
        "candidates": [candidate("node/1")],
        "correct_candidate_ids": ["nominatim:node/2"],
        "origin": "t",
    }
    with pytest.raises(DatasetError, match="not among the candidates"):
        load_verification_dataset(write_dataset(tmp_path, [case(resolution=resolution)]))


def test_unreadable_files_give_readable_errors(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="Dataset not found"):
        load_verification_dataset(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(DatasetError, match="not valid UTF-8 JSON"):
        load_verification_dataset(bad)


def test_shipped_dataset_is_valid_and_entirely_pending_review() -> None:
    loaded = load_verification_dataset(SHIPPED)
    cases = loaded.dataset.cases

    assert len(cases) == 26
    # Drafted with AI help: nothing may count as ground truth before a person reviews it.
    assert {c.review.status for c in cases} == {"pending_review"}
    assert loaded.incomplete == {}
    categories = {cat for c in cases for cat in c.categories}
    assert categories == {
        "opening_hours",
        "closing_days",
        "reservation",
        "admission_pricing",
        "ambiguous_place",
        "insufficient_evidence",
    }
