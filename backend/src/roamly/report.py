"""Markdown verification report from a saved `VerificationFile` (M5.1).

Pure and deterministic: no LLM call, no network access, and no new judgement. The
M4 results are only relabelled for display; verdicts and explanations are shown as
they were saved.

Website excerpts, page titles, claims, and error messages are untrusted text. They
are escaped so that they cannot add Markdown structure (headings, links, lists,
HTML), and only http(s) URLs become links.
"""

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from urllib.parse import quote, urlsplit

from roamly.domain import Claim, Evidence
from roamly.evidence import ClaimEvidence
from roamly.verification import ClaimVerification
from roamly.verification_cli import VerificationFile

# Fixed messages for Verification Failed; raw error details are never shown.
FAILED_LLM_ERROR_TEXT = "The automated check could not be completed because of a service error."
FAILED_OUTPUT_TEXT = "The automated check returned an unusable answer, so it was discarded."
FAILED_ADVICE_TEXT = "No verdict was produced; running the check again may help."

# Display labels only; the saved M4 results are not changed.
VERDICT_LABELS = {
    "supported": "Supported",
    "contradicted": "Contradicted",
    "insufficient_evidence": "Unable to Verify",
}
STATUS_LABELS = {"not_verified": "Not Verified", "failed": "Verification Failed"}

FETCH_REASON_TEXT = {
    "place_not_resolved": "the place was not confirmed, so its website was not fetched",
    "no_website": "no official website is known for this place",
    "invalid_url": "the website address is not a usable URL",
    "unsafe_url": "the website address was refused for safety reasons",
    "timeout": "the website did not respond in time",
    "network_error": "the website could not be reached",
    # Used when the status is not known (files made before it was recorded).
    "http_error": "the website answered with an HTTP error",
    "too_many_redirects": "the website redirected too many times",
    "not_html": "the website did not return a web page",
    "too_large": "the web page was too large to process",
    "no_text": "the web page contained no readable text",
    "robots_disallowed": "the website's robots.txt does not allow automated access",
    "robots_unavailable": "the website's robots.txt could not be retrieved",
    "out_of_scope": "the page is outside the official website",
    "no_page": "no official page was retrieved for this place",
    "llm_error": "the evidence extraction step failed",
    "missing_from_response": "the evidence extraction step returned no result for this claim",
}


def fetch_reason_text(reason: str, http_status: int | None = None) -> str:
    """A plain sentence for why a page was not available.

    HTTP failures name the status code and only what that code itself says; the reason
    behind a refusal (a block, a region limit, ...) is not known, so it is not guessed.
    """
    if reason == "http_error" and http_status is not None:
        return http_error_text(http_status)
    return FETCH_REASON_TEXT.get(reason, "the evidence was not available")


def http_error_text(status: int) -> str:
    if status in (401, 403):
        meaning = "the website refused access"
    elif status in (404, 410):
        meaning = "the website reported that the page was not found"
    elif status == 429:
        meaning = "the website refused the request because of too many requests"
    elif 500 <= status < 600:
        meaning = "the website reported a server error"
    else:
        meaning = "the website did not return the page"
    return f"{meaning} (HTTP {status})"


class ReportError(ValueError):
    """The verification file is internally inconsistent."""


@dataclass(frozen=True)
class ReportSummary:
    total: int
    supported: int
    contradicted: int
    unable_to_verify: int
    not_verified: int
    failed: int

    @property
    def completed(self) -> int:
        """Claims with a verdict; Not Verified and Verification Failed are excluded."""
        return self.supported + self.contradicted + self.unable_to_verify


def display_label(result: ClaimVerification) -> str:
    if result.status == "completed" and result.verdict is not None:
        return VERDICT_LABELS[result.verdict]
    return STATUS_LABELS[result.status]


def summarize(result: VerificationFile) -> ReportSummary:
    claims = result.claims

    def verdicts(verdict: str) -> int:
        return sum(c.status == "completed" and c.verdict == verdict for c in claims)

    return ReportSummary(
        total=len(claims),
        supported=verdicts("supported"),
        contradicted=verdicts("contradicted"),
        unable_to_verify=verdicts("insufficient_evidence"),
        not_verified=sum(c.status == "not_verified" for c in claims),
        failed=sum(c.status == "failed" for c in claims),
    )


# --- Markdown safety ------------------------------------------------------------

_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
# Characters with inline meaning: emphasis, code, links, HTML, entities, tables, and
# the closing sequence of a heading.
_INLINE = re.compile(r"([\\`*_\[\]<>&|~#])")
# Block markers at the start of a line (`#` is already escaped by _INLINE).
_LINE_START = re.compile(r"^(?:([>+=-])|(\d+)([.)]))")


def escape_inline(text: str) -> str:
    """One line of literal text: line breaks become spaces, markup is escaped."""
    flat = " ".join(_CONTROL.sub("", text).split())
    return _INLINE.sub(r"\\\1", flat)


def _escape_line(line: str) -> str:
    escaped = _INLINE.sub(r"\\\1", _CONTROL.sub("", line).replace("\t", " ").strip())
    return _LINE_START.sub(_escape_marker, escaped, count=1)


def _escape_marker(match: re.Match[str]) -> str:
    if match.group(1):  # "> quote", "- item", "+ item", "=== underline"
        return "\\" + match.group(1)
    return f"{match.group(2)}\\{match.group(3)}"  # "1. item" -> "1\. item"


def quote_block(text: str) -> str:
    """Literal multi-line text as a blockquote, keeping its line breaks."""
    lines = _CONTROL.sub("", text.replace("\r\n", "\n").replace("\r", "\n")).split("\n")
    return "\n".join(f"> {_escape_line(line)}".rstrip() for line in lines)


def safe_url(url: str | None) -> str | None:
    """The URL for a Markdown link target, or None unless it is a plain http(s) URL."""
    if not url or _CONTROL.search(url) or any(ch.isspace() for ch in url):
        return None
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        return None
    # Characters that could end the link target or open HTML are percent-encoded.
    return quote(url, safe="/:?#[]@!$&'*+,;=%-._~")


def link(url: str | None) -> str:
    target = safe_url(url)
    if target is None:
        return f"{escape_inline(url or '')} (not linked: not an http(s) URL)".lstrip()
    return f"[{escape_inline(url or '')}]({target})"


def format_time(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")


# --- Report ---------------------------------------------------------------------


def render_report(result: VerificationFile, *, generated_at: datetime | None = None) -> str:
    """The full Markdown report, one section per claim in the saved order."""
    generated_at = generated_at or datetime.now(UTC)
    claims = {c.id: c for c in result.evidence.pages.places.extraction.claims}
    records = {r.claim_id: r for r in result.evidence.claims}
    for verification in result.claims:
        if verification.claim_id not in claims or verification.claim_id not in records:
            raise ReportError(f"No claim or evidence record for {verification.claim_id!r}")

    sections = [
        _header(result, generated_at),
        _summary(summarize(result)),
        "## Claims",
    ]
    for number, verification in enumerate(result.claims, start=1):
        sections.append(
            _claim_section(
                number,
                claims[verification.claim_id],
                records[verification.claim_id],
                verification,
            )
        )
    sections.append(_limitations(result))
    return "\n\n".join(sections) + "\n"


def _header(result: VerificationFile, generated_at: datetime) -> str:
    destination = result.evidence.pages.places.destination
    times = sorted(r.fetched_at for r in result.evidence.claims if r.fetched_at is not None)
    if not times:
        retrieved = "no official website was retrieved"
    elif format_time(times[0]) == format_time(times[-1]):
        retrieved = format_time(times[0])
    else:
        retrieved = f"{format_time(times[0])} to {format_time(times[-1])}"
    lines = ["# Roamly Verification Report", ""]
    if destination:
        lines.append(f"- **Destination:** {escape_inline(destination)}")
    lines += [
        f"- **Report generated:** {format_time(generated_at)}",
        f"- **Website evidence retrieved:** {retrieved}",
        "",
        "Each claim from the travel guide was compared with text retrieved from the "
        "official website of the place, at the retrieval time above. Evidence excerpts "
        "are quoted in their original language. The verdicts come from an automated "
        "(LLM-based) reading of that evidence.",
    ]
    return "\n".join(lines)


def _summary(summary: ReportSummary) -> str:
    return "\n".join(
        [
            "## Summary",
            "",
            "| Result | Claims |",
            "| --- | ---: |",
            f"| Supported | {summary.supported} |",
            f"| Contradicted | {summary.contradicted} |",
            f"| Unable to Verify | {summary.unable_to_verify} |",
            f"| Not Verified | {summary.not_verified} |",
            f"| Verification Failed | {summary.failed} |",
            f"| **Total** | **{summary.total}** |",
            "",
            f"Checks completed: {summary.completed} of {summary.total}.",
            "",
            "- **Unable to Verify:** the check was completed, but the evidence was not "
            "enough to support or contradict the claim.",
            "- **Not Verified:** the claim could not be checked, because no official "
            "website content was available or evidence extraction did not complete.",
            "- **Verification Failed:** an error occurred during the automated check; "
            "there is no result.",
        ]
    )


def _claim_section(
    number: int, claim: Claim, record: ClaimEvidence, verification: ClaimVerification
) -> str:
    label = display_label(verification)
    lines = [
        f"### {number}. {escape_inline(claim.place_name)}: {label}",
        "",
        "**Claim in the guide:**",
        "",
        quote_block(claim.original_excerpt),
    ]
    if " ".join(claim.original_excerpt.split()) != claim.normalized_statement.strip():
        lines += ["", f"**Checked as:** {escape_inline(claim.normalized_statement)}"]
    if claim.scope:
        lines.append("")
        lines.append(f"**Applies to:** {escape_inline('; '.join(claim.scope))}")
    lines += ["", f"**Result:** {label}"]

    if verification.status == "completed":
        lines += ["", f"**Explanation:** {escape_inline(verification.explanation)}"]
    elif verification.status == "not_verified":
        lines += ["", f"**Why it was not verified:** {_not_verified_reason(record)}."]
    else:
        # The raw error stays in the verification file for developers; readers get a
        # fixed, non-technical message chosen only by the kind of failure.
        cause = FAILED_LLM_ERROR_TEXT if verification.reason == "llm_error" else FAILED_OUTPUT_TEXT
        lines += ["", f"**Why there is no result:** {cause} {FAILED_ADVICE_TEXT}"]

    lines += _evidence_lines(record, verification)
    return "\n".join(lines)


NO_EVIDENCE_TEXT = "No relevant content was found on the official page that was checked."


def user_reason_text(verification: ClaimVerification, record: ClaimEvidence) -> str | None:
    """A plain, non-technical sentence for a result without an LLM verdict, else None.

    Not Verified gets the upstream cause, Verification Failed a fixed message (never
    the raw error), and Unable to Verify without evidence says that nothing was found.
    """
    if verification.status == "not_verified":
        return f"Not verified: {fetch_reason_text(record.reason or '', record.http_status)}."
    if verification.status == "failed":
        cause = FAILED_LLM_ERROR_TEXT if verification.reason == "llm_error" else FAILED_OUTPUT_TEXT
        return f"{cause} {FAILED_ADVICE_TEXT}"
    if verification.reason == "no_evidence_found":
        return NO_EVIDENCE_TEXT
    return None


def _not_verified_reason(record: ClaimEvidence) -> str:
    reason = record.reason or "unknown"
    return f"{fetch_reason_text(reason, record.http_status)} (`{reason}`)"


def _evidence_lines(record: ClaimEvidence, verification: ClaimVerification) -> list[str]:
    by_id = {item.id: item for item in record.evidence}
    unknown = [i for i in verification.evidence_ids if i not in by_id]
    if unknown:
        raise ReportError(
            f"Claim {verification.claim_id!r} cites unknown evidence: {', '.join(unknown)}"
        )
    cited = [by_id[i] for i in verification.evidence_ids]
    others = [item for item in record.evidence if item.id not in verification.evidence_ids]

    if record.status == "none_found":
        checked = f": {link(record.source_url)}" if record.source_url else ""
        retrieved = f" (retrieved {format_time(record.fetched_at)})" if record.fetched_at else ""
        searched = len(record.retrieval.pages_searched) if record.retrieval else 1
        if searched > 1:
            return [
                "",
                f"**Evidence:** no relevant content was found on the {searched} official "
                f"pages that were checked, starting from{checked}{retrieved}.",
            ]
        return [
            "",
            "**Evidence:** no relevant content was found on the official page that was "
            f"checked{checked}{retrieved}.",
        ]
    if not record.evidence:
        return ["", "**Evidence:** none (no official website content was checked)."]

    lines: list[str] = []
    if cited:
        lines += ["", "**Evidence cited for this result:**"]
        lines += _excerpts(cited)
    if others:
        heading = "Other excerpts found" if cited else "Excerpts found"
        lines += ["", f"**{heading} (not cited for this result):**"]
        lines += _excerpts(others)
    return lines


def _excerpts(items: list[Evidence]) -> list[str]:
    lines: list[str] = []
    for item in items:
        lines += [
            "",
            f"- **{escape_inline(item.id)}** from {link(str(item.source_url))}, "
            f"retrieved {format_time(item.retrieved_at)}",
            "",
            quote_block(item.content_excerpt),
        ]
    return lines


def _limitations(result: VerificationFile) -> str:
    lines = [
        "## Limitations",
        "",
        "- Results are based only on the website evidence that was retrieved.",
        "- A Supported claim is not a guarantee that the information will stay accurate.",
        "- Unable to Verify does not mean the claim is false.",
        "- Website information may have changed after it was retrieved.",
        "- The current version mainly checks the home page of each official website.",
        "- The automated (LLM-based) verification can still misread the evidence.",
    ]
    attribution = result.evidence.pages.places.attribution
    if attribution:
        lines += ["", escape_inline(attribution)]
    return "\n".join(lines)
