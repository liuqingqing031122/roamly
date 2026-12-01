from pathlib import Path

import pytest

from roamly.report import display_label, summarize
from roamly.verification_cli import VerificationFile
from roamly.web.results import build_results, build_segments, find_anchor
from roamly.web.schemas import AnchorView

FIXTURES = Path(__file__).parent / "fixtures"
GUIDE_TEXT = (FIXTURES / "porto_guide.txt").read_text(encoding="utf-8")


def porto() -> VerificationFile:
    text = (FIXTURES / "porto_verification.json").read_text(encoding="utf-8")
    return VerificationFile.model_validate_json(text)


def anchor(start: int, end: int, occurrences: int = 1) -> AnchorView:
    return AnchorView(start=start, end=end, occurrences=occurrences)


# --- Anchors --------------------------------------------------------------------


def test_anchor_of_a_single_excerpt() -> None:
    assert find_anchor("Open daily. Closed Mondays.", "Closed Mondays") == anchor(12, 26)


def test_repeated_excerpt_anchors_the_first_occurrence() -> None:
    text = "Open daily. Later: Open daily."

    assert find_anchor(text, "Open daily") == anchor(0, 10, occurrences=2)


def test_overlapping_occurrences_are_counted() -> None:
    assert find_anchor("aaaa", "aa") == anchor(0, 2, occurrences=3)


def test_excerpt_across_lines() -> None:
    text = "The tower is open\ndaily from 9am to 7pm."

    found = find_anchor(text, "open\ndaily")

    assert found == anchor(13, 23)
    assert text[found.start : found.end] == "open\ndaily"


@pytest.mark.parametrize("excerpt", ["", "open daily", "missing"])
def test_no_anchor_without_an_exact_occurrence(excerpt: str) -> None:
    # "open daily" differs from the guide's "open\ndaily": anchors need the exact span.
    assert find_anchor("The tower is open\ndaily.", excerpt) is None


def test_anchor_uses_code_point_offsets() -> None:
    text = "★ Café ★ open"

    found = find_anchor(text, "open")

    assert found is not None and text[found.start : found.end] == "open"
    assert found.start == 9


# --- Segments -------------------------------------------------------------------


def pieces(text: str, anchors: list[tuple[str, AnchorView]]) -> list[tuple[str, list[str]]]:
    return [(s.text, s.claim_ids) for s in build_segments(text, anchors)]


def test_segments_cover_the_whole_text() -> None:
    text = "Intro. Claim A. Middle. Claim B. End."

    result = pieces(text, [("a", anchor(7, 14)), ("b", anchor(24, 31))])

    assert result == [
        ("Intro. ", []),
        ("Claim A", ["a"]),
        (". Middle. ", []),
        ("Claim B", ["b"]),
        (". End.", []),
    ]
    assert "".join(t for t, _ in result) == text


def test_overlapping_excerpts_share_the_overlap() -> None:
    text = "Open daily from 9am to 7pm."
    # a: "Open daily from 9am", b: "from 9am to 7pm"
    result = pieces(text, [("a", anchor(0, 19)), ("b", anchor(11, 26))])

    assert result == [
        ("Open daily ", ["a"]),
        ("from 9am", ["a", "b"]),
        (" to 7pm", ["b"]),
        (".", []),
    ]


def test_identical_and_nested_excerpts() -> None:
    text = "Closed on Sundays."

    same = pieces(text, [("a", anchor(0, 17)), ("b", anchor(0, 17))])
    nested = pieces(text, [("a", anchor(0, 17)), ("b", anchor(10, 17))])

    assert same == [("Closed on Sundays", ["a", "b"]), (".", [])]
    assert nested == [("Closed on ", ["a"]), ("Sundays", ["a", "b"]), (".", [])]


def test_adjacent_excerpts_stay_separate() -> None:
    assert pieces("AB", [("a", anchor(0, 1)), ("b", anchor(1, 2))]) == [("A", ["a"]), ("B", ["b"])]


def test_segments_without_anchors_and_of_empty_text() -> None:
    assert pieces("plain", []) == [("plain", [])]
    assert pieces("", []) == []


# --- Results from the real Porto files ------------------------------------------


def test_porto_results_match_the_verification_file() -> None:
    result = porto()

    view = build_results("20261201-093000-abcdef", GUIDE_TEXT, result)

    assert view.destination == "Porto, Portugal"
    assert view.guide_text == GUIDE_TEXT
    assert [c.claim_id for c in view.claims] == [v.claim_id for v in result.claims]
    assert [c.label for c in view.claims] == [display_label(v) for v in result.claims]
    assert [(c.status, c.verdict) for c in view.claims] == [
        (v.status, v.verdict) for v in result.claims
    ]
    summary = summarize(result)
    assert (view.summary.supported, view.summary.unable_to_verify) == (
        summary.supported,
        summary.unable_to_verify,
    )
    assert view.summary.completed_checks == summary.completed
    assert "".join(s.text for s in view.segments) == GUIDE_TEXT


def test_porto_anchors_include_a_multi_line_excerpt() -> None:
    view = build_results("r", GUIDE_TEXT, porto())

    claim1 = view.claims[0]
    assert claim1.original_excerpt == "Entry requires a ticket bought\nonline in advance"
    assert claim1.anchor is not None
    assert GUIDE_TEXT[claim1.anchor.start : claim1.anchor.end] == claim1.original_excerpt
    assert all(c.anchor is not None and c.anchor.occurrences == 1 for c in view.claims)
    annotated = [s for s in view.segments if s.claim_ids]
    assert [s.claim_ids for s in annotated] == [[f"claim-{n}"] for n in range(1, 6)]


def test_porto_claim_details() -> None:
    view = build_results("r", GUIDE_TEXT, porto())
    by_id = {c.claim_id: c for c in view.claims}

    lello = by_id["claim-1"]
    assert lello.label == "Unable to Verify"
    assert lello.explanation is not None and lello.reason_text is None
    assert [e.evidence_id for e in lello.evidence] == [
        "claim-1-ev-1",
        "claim-1-ev-2",
        "claim-1-ev-3",
    ]
    assert all(e.cited and e.source_url == "https://livrarialello.pt/" for e in lello.evidence)

    cafe = by_id["claim-4"]  # no evidence found on the checked page
    assert cafe.explanation is None
    assert (
        cafe.reason_text == "No relevant content was found on the official page that was checked."
    )
    assert cafe.checked_url == "https://www.cafemajestic.com/pt/Utilidades/Homepage.aspx"
    assert cafe.evidence == []

    closed = by_id["claim-5"]
    assert closed.evidence[0].excerpt == "★ Aberto de Segunda a Sábado das 9:00h às 23:00h ★"
    assert "inference" in (closed.explanation or "")
    times = [c.retrieved_at for c in view.claims if c.retrieved_at is not None]
    assert (view.retrieved_from, view.retrieved_to) == (min(times), max(times))


def test_cited_evidence_comes_first() -> None:
    result = porto()
    result.claims[0] = result.claims[0].model_copy(update={"evidence_ids": ["claim-1-ev-3"]})

    claim1 = build_results("r", GUIDE_TEXT, result).claims[0]

    assert [(e.evidence_id, e.cited) for e in claim1.evidence] == [
        ("claim-1-ev-3", True),
        ("claim-1-ev-1", False),
        ("claim-1-ev-2", False),
    ]


def test_unsafe_checked_url_is_dropped() -> None:
    result = porto()
    result.evidence.claims[3].source_url = "javascript:alert(1)"

    assert build_results("r", GUIDE_TEXT, result).claims[3].checked_url is None


def test_not_verified_and_failed_get_plain_reasons() -> None:
    result = porto()
    record = result.evidence.claims[0]
    result.evidence.claims[0] = record.model_validate(
        {
            "claim_id": "claim-1",
            "place_name": record.place_name,
            "status": "page_unavailable",
            "reason": "robots_disallowed",
        }
    )
    base = result.claims[0].model_dump()
    result.claims[0] = result.claims[0].model_validate(
        base
        | {
            "status": "not_verified",
            "verdict": None,
            "reason": "page_unavailable",
            "explanation": "Not verified: no official page was available (robots_disallowed).",
            "evidence_ids": [],
            "source_urls": [],
            "evidence_status": "page_unavailable",
            "evidence_reason": "robots_disallowed",
        }
    )
    result.claims[2] = result.claims[2].model_validate(
        result.claims[2].model_dump()
        | {
            "status": "failed",
            "verdict": None,
            "reason": "invalid_verdict",
            "explanation": "Verification failed; the LLM output was rejected.",
            "evidence_ids": [],
            "source_urls": [],
            "error": "Unknown verdict 'true' from http://10.0.0.5",
        }
    )

    view = build_results("r", GUIDE_TEXT, result)
    dumped = view.model_dump_json()

    assert view.claims[0].label == "Not Verified"
    assert view.claims[0].reason_text == (
        "Not verified: the website's robots.txt does not allow automated access."
    )
    assert view.claims[0].evidence == [] and view.claims[0].checked_url is None
    assert view.claims[2].label == "Verification Failed"
    assert view.claims[2].reason_text == (
        "The automated check returned an unusable answer, so it was discarded. "
        "No verdict was produced; running the check again may help."
    )
    assert view.claims[2].explanation is None
    assert all(e.cited is False for e in view.claims[2].evidence)
    assert "10.0.0.5" not in dumped and "Unknown verdict" not in dumped
