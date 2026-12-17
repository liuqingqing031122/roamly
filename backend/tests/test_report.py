from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from roamly.report import (
    ReportError,
    ReportSummary,
    display_label,
    escape_inline,
    fetch_reason_text,
    quote_block,
    render_report,
    safe_url,
    summarize,
    user_reason_text,
)
from roamly.verification import ClaimVerification
from roamly.verification_cli import VerificationFile

FIXTURE = Path(__file__).parent / "fixtures" / "porto_verification.json"
GENERATED_AT = datetime(2026, 11, 29, 10, 30, tzinfo=UTC)


def porto() -> VerificationFile:
    return VerificationFile.model_validate_json(FIXTURE.read_text(encoding="utf-8"))


def report(result: VerificationFile | None = None) -> str:
    return render_report(result or porto(), generated_at=GENERATED_AT)


def section(text: str, number: int) -> str:
    """The Markdown of one claim section."""
    start = text.index(f"\n### {number}. ")
    end = text.find("\n### ", start + 1)
    return text[start : end if end != -1 else text.index("\n## Limitations")]


def set_result(result: VerificationFile, index: int, **fields: object) -> None:
    data = result.claims[index].model_dump() | fields
    result.claims[index] = ClaimVerification.model_validate(data)


def not_verified(
    result: VerificationFile, index: int, reason: str, http_status: int | None = None
) -> None:
    """Make claim `index` look as if its page had not been available."""
    record = result.evidence.claims[index]
    result.evidence.claims[index] = record.model_validate(
        {
            "claim_id": record.claim_id,
            "place_name": record.place_name,
            "status": "page_unavailable",
            "reason": reason,
            "http_status": http_status,
        }
    )
    set_result(
        result,
        index,
        status="not_verified",
        verdict=None,
        reason="page_unavailable",
        explanation=f"Not verified: no official page was available ({reason}).",
        evidence_ids=[],
        source_urls=[],
        evidence_status="page_unavailable",
        evidence_reason=reason,
    )


# --- Porto report ---------------------------------------------------------------


def test_porto_header_and_summary() -> None:
    text = report()

    assert text.startswith("# Roamly Verification Report\n")
    assert "- **Destination:** Porto, Portugal" in text
    assert "- **Report generated:** 2026-11-29 10:30 UTC" in text
    assert "- **Website evidence retrieved:** 2026-11-26 13:57 UTC" in text
    assert "| Supported | 3 |" in text
    assert "| Contradicted | 0 |" in text
    assert "| Unable to Verify | 2 |" in text
    assert "| Not Verified | 0 |" in text
    assert "| Verification Failed | 0 |" in text
    assert "| **Total** | **5** |" in text
    assert "Checks completed: 5 of 5." in text
    assert "Place data © OpenStreetMap contributors, ODbL 1.0" in text


def test_claims_keep_their_order_and_labels() -> None:
    text = report()

    headings = [line for line in text.splitlines() if line.startswith("### ")]
    assert headings == [
        "### 1. Lello Bookshop: Unable to Verify",
        "### 2. Lello Bookshop: Supported",
        "### 3. Torre dos Clérigos: Supported",
        "### 4. Majestic Café: Unable to Verify",
        "### 5. Majestic Café: Supported",
    ]


def test_original_excerpt_is_quoted_with_the_normalized_statement() -> None:
    claim1 = section(report(), 1)

    assert "> Entry requires a ticket bought\n> online in advance" in claim1
    assert (
        "**Checked as:** Entry to Lello Bookshop requires a ticket bought online in advance."
        in claim1
    )


def test_normalized_statement_is_omitted_when_it_equals_the_excerpt() -> None:
    result = porto()
    claim = result.evidence.pages.places.extraction.claims[4]
    claim.original_excerpt = claim.normalized_statement

    assert "Checked as" not in section(report(result), 5)


def test_scope_is_shown() -> None:
    assert "**Applies to:** every day" in section(report(), 2)


def test_portuguese_evidence_is_kept_verbatim_with_its_source() -> None:
    claim3 = section(report(), 3)

    assert "> Horários\n> Todos os dias\n> 09h00 às 19h00" in claim3
    assert (
        "- **claim-3-ev-1** from [https://www.torredosclerigos.pt/]"
        "(https://www.torredosclerigos.pt/), retrieved 2026-11-26 13:57 UTC"
    ) in claim3


def test_several_excerpts_each_with_their_own_source() -> None:
    claim1 = section(report(), 1)

    for n in (1, 2, 3):
        assert f"- **claim-1-ev-{n}** from [https://livrarialello.pt/]" in claim1
    assert claim1.index("claim-1-ev-1") < claim1.index("Comprar Bilhete")
    assert claim1.index("Comprar Bilhete") < claim1.index("claim-1-ev-2")
    assert "> A visita à Manifesto Library está incluída no ticket-voucher" in claim1


def test_inference_in_the_explanation_is_kept() -> None:
    claim5 = section(report(), 5)

    assert "### 5. Majestic Café: Supported" in claim5
    assert "this inference assumes the listed days are the complete opening schedule." in claim5


def test_no_evidence_names_the_checked_page() -> None:
    claim4 = section(report(), 4)

    assert "### 4. Majestic Café: Unable to Verify" in claim4
    assert "no relevant content was found on the official page that was checked" in claim4
    assert "(https://www.cafemajestic.com/pt/Utilidades/Homepage.aspx)" in claim4
    assert "retrieved 2026-11-26 13:57 UTC" in claim4
    assert "Evidence cited" not in claim4


def test_uncited_excerpts_are_listed_separately() -> None:
    result = porto()
    set_result(result, 0, evidence_ids=["claim-1-ev-2"])

    claim1 = section(report(result), 1)

    cited = claim1.index("**Evidence cited for this result:**")
    others = claim1.index("**Other excerpts found (not cited for this result):**")
    assert cited < claim1.index("claim-1-ev-2") < others
    assert others < claim1.index("claim-1-ev-1")
    assert others < claim1.index("claim-1-ev-3")


def test_excerpts_without_any_citation() -> None:
    result = porto()
    set_result(result, 0, evidence_ids=[], source_urls=[])

    claim1 = section(report(result), 1)

    assert "Evidence cited" not in claim1
    assert "**Excerpts found (not cited for this result):**" in claim1
    assert "> Comprar Bilhete" in claim1


# --- Status and verdict mapping -------------------------------------------------


@pytest.mark.parametrize(
    ("fields", "label"),
    [
        ({"status": "completed", "verdict": "supported"}, "Supported"),
        ({"status": "completed", "verdict": "contradicted"}, "Contradicted"),
        ({"status": "completed", "verdict": "insufficient_evidence"}, "Unable to Verify"),
        (
            {"status": "not_verified", "verdict": None, "reason": "page_unavailable"},
            "Not Verified",
        ),
        (
            {"status": "failed", "verdict": None, "reason": "llm_error", "error": "x"},
            "Verification Failed",
        ),
    ],
)
def test_display_labels(fields: dict[str, object], label: str) -> None:
    result = ClaimVerification.model_validate(
        {
            "claim_id": "claim-1",
            "place_name": "X",
            "explanation": "Because.",
            "evidence_ids": ["claim-1-ev-1"],
            "evidence_status": "found",
        }
        | fields
    )

    assert display_label(result) == label


def test_not_verified_shows_the_upstream_reason() -> None:
    result = porto()
    not_verified(result, 0, "robots_disallowed")

    text = report(result)
    claim1 = section(text, 1)

    assert "### 1. Lello Bookshop: Not Verified" in claim1
    assert "**Why it was not verified:** the website's robots.txt does not allow" in claim1
    assert "(`robots_disallowed`)" in claim1
    assert "**Evidence:** none (no official website content was checked)." in claim1
    assert "Explanation" not in claim1
    assert "| Not Verified | 1 |" in text
    assert "| Unable to Verify | 1 |" in text
    assert "Checks completed: 4 of 5." in text


RAW_ERROR = (
    "LLM call failed: DeepSeek API returned HTTP 500: upstream http://10.0.0.5:8080/v1 "
    "Traceback (most recent call last): [boom](javascript:alert(1))"
)


def failed(result: VerificationFile, index: int, reason: str) -> None:
    set_result(
        result,
        index,
        status="failed",
        verdict=None,
        reason=reason,
        explanation="Verification failed; there is no verdict.",
        evidence_ids=[],
        source_urls=[],
        error=RAW_ERROR,
    )


def test_failed_shows_a_plain_message_and_no_verdict() -> None:
    result = porto()
    failed(result, 2, "llm_error")

    text = report(result)
    claim3 = section(text, 3)

    assert "### 3. Torre dos Clérigos: Verification Failed" in claim3
    assert (
        "**Why there is no result:** The automated check could not be completed because of "
        "a service error. No verdict was produced; running the check again may help."
    ) in claim3
    # The excerpts found by M3.2 are still shown, but nothing is cited.
    assert "**Excerpts found (not cited for this result):**" in claim3
    assert "| Verification Failed | 1 |" in text
    assert "| Supported | 2 |" in text
    assert "Checks completed: 4 of 5." in text


@pytest.mark.parametrize(
    "reason",
    [
        "invalid_verdict",
        "wrong_claim_id",
        "empty_explanation",
        "unknown_evidence_id",
        "other_claim_evidence_id",
        "missing_evidence_ids",
    ],
)
def test_rejected_llm_output_has_its_own_plain_message(reason: str) -> None:
    result = porto()
    failed(result, 2, reason)

    claim3 = section(report(result), 3)

    assert "returned an unusable answer, so it was discarded." in claim3
    assert reason not in claim3


@pytest.mark.parametrize("reason", ["llm_error", "invalid_verdict"])
def test_raw_error_details_are_never_shown(reason: str) -> None:
    result = porto()
    failed(result, 2, reason)

    text = report(result)

    for detail in ["DeepSeek", "HTTP 500", "10.0.0.5", "Traceback", "boom", "javascript", "Error:"]:
        assert detail not in text
    # The raw error is kept in the verification data for developers.
    assert result.claims[2].error == RAW_ERROR


def test_summary_counts() -> None:
    result = porto()
    set_result(result, 1, verdict="contradicted")
    not_verified(result, 3, "no_website")

    assert summarize(result) == ReportSummary(
        total=5, supported=2, contradicted=1, unable_to_verify=1, not_verified=1, failed=0
    )
    assert summarize(result).completed == 4


# --- Times ----------------------------------------------------------------------


def test_retrieval_range_and_time_zones() -> None:
    result = porto()
    result.evidence.claims[2].fetched_at = datetime(2026, 11, 27, 9, 0, tzinfo=UTC)
    local = timezone(timedelta(hours=2))

    text = render_report(result, generated_at=datetime(2026, 11, 29, 12, 0, tzinfo=local))

    assert "- **Report generated:** 2026-11-29 10:00 UTC" in text
    assert "- **Website evidence retrieved:** 2026-11-26 13:57 UTC to 2026-11-27 09:00 UTC" in text


def test_no_retrieval_time_when_nothing_was_fetched() -> None:
    result = porto()
    for index in range(5):
        not_verified(result, index, "no_website")
    result.evidence.pages.places.destination = None

    text = report(result)

    assert "- **Website evidence retrieved:** no official website was retrieved" in text
    assert "Destination" not in text
    assert "Checks completed: 0 of 5." in text


# --- Markdown safety ------------------------------------------------------------


def test_excerpt_markup_cannot_change_the_report_structure() -> None:
    result = porto()
    record = result.evidence.claims[2]
    record.evidence[0].content_excerpt = (
        "# Closed\n## Fake heading\n1. item\n- item\n> quote\n    code\n"
        "<script>alert(1)</script>\n[click](javascript:alert(1)) ![img](http://x/y.png)\n"
        "**bold** _it_ `code` | pipe &amp;\x07"
    )

    claim3 = section(report(result), 3)

    assert "> \\# Closed\n> \\#\\# Fake heading\n> 1\\. item\n> \\- item\n> \\> quote" in claim3
    assert "> code\n" in claim3
    assert "> \\<script\\>alert(1)\\</script\\>" in claim3
    assert "\\[click\\](javascript:alert(1)) !\\[img\\](http://x/y.png)" in claim3
    assert "\\*\\*bold\\*\\* \\_it\\_ \\`code\\` \\| pipe \\&amp;" in claim3
    assert "\x07" not in claim3
    assert [line for line in claim3.splitlines() if line.startswith("#")] == [
        "### 3. Torre dos Clérigos: Supported"
    ]


def test_place_names_and_explanations_stay_on_one_line() -> None:
    result = porto()
    result.evidence.pages.places.extraction.claims[2].place_name = "Torre\n# Injected ##"
    set_result(result, 2, explanation="Fine.\n\n## Injected\n[x](http://evil.example)")

    claim3 = section(report(result), 3)

    assert "### 3. Torre \\# Injected \\#\\#: Supported" in claim3
    assert "**Explanation:** Fine. \\#\\# Injected \\[x\\](http://evil.example)" in claim3


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://example.org/a_b?q=1#x", "https://example.org/a_b?q=1#x"),
        ("https://example.org/a(b)<c>", "https://example.org/a%28b%29%3Cc%3E"),
        ("HTTP://example.org/", "HTTP://example.org/"),
        ("javascript:alert(1)", None),
        ("data:text/html,hi", None),
        ("ftp://example.org/", None),
        ("https://", None),
        ("https://exa mple.org/", None),
        ("https://example.org/\nx", None),
        ("", None),
        (None, None),
    ],
)
def test_safe_url(url: str | None, expected: str | None) -> None:
    assert safe_url(url) == expected


def test_unsafe_checked_page_url_is_not_linked() -> None:
    result = porto()
    result.evidence.claims[3].source_url = "javascript:alert(1)"

    claim4 = section(report(result), 4)

    assert "](javascript" not in claim4
    assert "javascript:alert(1) (not linked: not an http(s) URL)" in claim4


def test_link_text_and_target_are_escaped() -> None:
    result = porto()
    result.evidence.claims[3].source_url = "https://cafe.example/a_(b)"

    claim4 = section(report(result), 4)

    assert "[https://cafe.example/a\\_(b)](https://cafe.example/a_%28b%29)" in claim4


def test_escape_helpers() -> None:
    assert escape_inline("a\nb\t c") == "a b c"
    assert escape_inline("[x](y)") == "\\[x\\](y)"
    assert quote_block("a\n\nb") == "> a\n>\n> b"
    assert quote_block("2) x\r\n=== ") == "> 2\\) x\n> \\==="


# --- Inconsistent input ---------------------------------------------------------


def test_unknown_cited_evidence_is_an_error() -> None:
    result = porto()
    set_result(result, 1, evidence_ids=["claim-2-ev-9"])

    with pytest.raises(ReportError, match="claim-2-ev-9"):
        report(result)


def test_missing_claim_is_an_error() -> None:
    result = porto()
    result.evidence.pages.places.extraction.claims.pop(0)

    with pytest.raises(ReportError, match="claim-1"):
        report(result)


# --- HTTP failures ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "text"),
    [
        (403, "the website refused access (HTTP 403)"),
        (401, "the website refused access (HTTP 401)"),
        (404, "the website reported that the page was not found (HTTP 404)"),
        (410, "the website reported that the page was not found (HTTP 410)"),
        (429, "the website refused the request because of too many requests (HTTP 429)"),
        (500, "the website reported a server error (HTTP 500)"),
        (503, "the website reported a server error (HTTP 503)"),
        (418, "the website did not return the page (HTTP 418)"),
        (204, "the website did not return the page (HTTP 204)"),
    ],
)
def test_http_errors_name_their_status(status: int, text: str) -> None:
    assert fetch_reason_text("http_error", status) == text


@pytest.mark.parametrize(
    ("reason", "text"),
    [
        ("http_error", "the website answered with an HTTP error"),  # status not recorded
        ("timeout", "the website did not respond in time"),
        ("network_error", "the website could not be reached"),
        ("robots_disallowed", "the website's robots.txt does not allow automated access"),
        ("no_text", "the web page contained no readable text"),
        ("something_new", "the evidence was not available"),
    ],
)
def test_other_reasons_are_unchanged(reason: str, text: str) -> None:
    assert fetch_reason_text(reason) == text
    assert fetch_reason_text(reason, 403 if reason != "http_error" else None) == text


def test_a_refused_page_is_not_verified_with_its_status() -> None:
    result = porto()
    not_verified(result, 0, "http_error", http_status=403)

    claim1 = section(report(result), 1)
    record, verification = result.evidence.claims[0], result.claims[0]

    assert "### 1. Lello Bookshop: Not Verified" in claim1
    assert (
        "**Why it was not verified:** the website refused access (HTTP 403) (`http_error`)."
        in claim1
    )
    assert "error page" not in claim1
    assert user_reason_text(verification, record) == (
        "Not verified: the website refused access (HTTP 403)."
    )
    assert verification.verdict is None and verification.evidence_reason == "http_error"


def test_files_without_a_recorded_status_still_load_and_read_neutrally() -> None:
    result = porto()
    not_verified(result, 0, "http_error")
    data = result.model_dump(mode="json")
    del data["evidence"]["claims"][0]["http_status"]  # as written before the field existed

    old = VerificationFile.model_validate(data)

    assert old.evidence.claims[0].http_status is None
    assert "the website answered with an HTTP error (`http_error`)" in section(report(old), 1)
