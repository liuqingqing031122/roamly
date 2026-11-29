import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from roamly.cli import CLIError
from roamly.domain import Claim, Evidence
from roamly.evidence import ClaimEvidence
from roamly.evidence_cli import EvidenceFile
from roamly.extraction import ExtractionResult
from roamly.llm.deepseek import DeepSeekClient
from roamly.places_cli import PlaceResolutionFile
from roamly.verification_cli import (
    EXIT_ERROR,
    EXIT_VERIFICATION_FAILED,
    VerificationFile,
    main,
)
from roamly.web_fetch_cli import SourcePageFile

API_KEY = "sk-test-secret-key"
FETCHED_AT = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)


def claim(claim_id: str, place: str, statement: str, scope: list[str]) -> Claim:
    return Claim(
        id=claim_id,
        place_name=place,
        claim_type="opening_hours",
        original_excerpt=statement,
        normalized_statement=statement,
        scope=scope,
    )


def found(claim_id: str, place: str, url: str, *excerpts: str) -> ClaimEvidence:
    return ClaimEvidence(
        claim_id=claim_id,
        place_name=place,
        status="found",
        source_type="official_website",
        source_url=url,
        fetched_at=FETCHED_AT,
        evidence=[
            Evidence(
                id=f"{claim_id}-ev-{n}",
                claim_id=claim_id,
                source_url=url,
                source_title=place,
                content_excerpt=excerpt,
                retrieved_at=FETCHED_AT,
            )
            for n, excerpt in enumerate(excerpts, start=1)
        ],
    )


def make_evidence_file() -> EvidenceFile:
    claims = [
        claim("claim-1", "Lello Bookshop", "Lello Bookshop requires online tickets.", []),
        claim("claim-2", "Lello Bookshop", "Lello Bookshop opens at 9am every day.", ["every day"]),
        claim("claim-3", "Torre dos Clérigos", "The tower opens at 8am.", []),
        claim("claim-4", "Majestic Café", "Majestic Café takes groups only.", []),
        claim("claim-5", "Majestic Café", "Majestic Café is closed on Sundays.", ["on Sundays"]),
    ]
    records = [
        ClaimEvidence(
            claim_id="claim-1",
            place_name="Lello Bookshop",
            status="page_unavailable",
            reason="robots_disallowed",
        ),
        found("claim-2", "Lello Bookshop", "https://lello.example/", "aberto diariamente, 09:00"),
        found("claim-3", "Torre dos Clérigos", "https://torre.example/", "09h00 às 19h00"),
        ClaimEvidence(
            claim_id="claim-4",
            place_name="Majestic Café",
            status="none_found",
            source_type="official_website",
            source_url="https://cafe.example/",
            fetched_at=FETCHED_AT,
        ),
        found("claim-5", "Majestic Café", "https://cafe.example/", "Aberto de Segunda a Sábado"),
    ]
    pages = SourcePageFile(
        places=PlaceResolutionFile(
            destination="Porto, Portugal",
            extraction=ExtractionResult(claims=claims, skipped=[]),
            resolutions=[],
        ),
        pages=[],
    )
    return EvidenceFile(
        prompt_version="evidence-v1",
        model_settings={"provider": "deepseek"},
        pages=pages,
        claims=records,
        issues=[],
    )


def completion(output: object) -> dict[str, object]:
    return {
        "choices": [
            {
                "message": {"role": "assistant", "content": json.dumps(output)},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
    }


ANSWERS = {
    "claim-2": {
        "claim_id": "claim-2",
        "verdict": "supported",
        "explanation": "The site says it opens daily at 09:00.",
        "evidence_ids": ["claim-2-ev-1"],
    },
    "claim-3": {
        "claim_id": "claim-3",
        "verdict": "contradicted",
        "explanation": "The official hours start at 09:00, not 8am.",
        "evidence_ids": ["claim-3-ev-1"],
    },
    "claim-5": {
        "claim_id": "claim-5",
        "verdict": "insufficient_evidence",
        "explanation": "Hours are listed for Monday to Saturday; Sunday is not mentioned.",
        "evidence_ids": ["claim-5-ev-1"],
    },
}


class MockDeepSeek:
    """Answers by claim: the user prompt tells which claim is being verified."""

    def __init__(self, overrides: dict[str, httpx.Response] | None = None) -> None:
        self.overrides = overrides or {}
        self.requests: list[dict[str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        self.requests.append(payload)
        user_prompt = payload["messages"][1]["content"]
        claim_id = json.loads(user_prompt.split("<claim>\n")[1].split("\n</claim>")[0])["claim_id"]
        if claim_id in self.overrides:
            return self.overrides[claim_id]
        return httpx.Response(200, json=completion(ANSWERS[claim_id]))

    def factory(self) -> Callable[[], DeepSeekClient]:
        return lambda: DeepSeekClient(API_KEY, transport=httpx.MockTransport(self.handler))


@pytest.fixture
def evidence_file(tmp_path: Path) -> Path:
    path = tmp_path / "evidence.json"
    path.write_text(make_evidence_file().model_dump_json(indent=2), encoding="utf-8")
    return path


def run(evidence_file: Path, api: MockDeepSeek, tmp_path: Path, *extra: str) -> int:
    argv = [str(evidence_file), "--cache-dir", str(tmp_path / "cache"), *extra]
    return main(argv, client_factory=api.factory())


def test_summary_and_output_file(
    evidence_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    api = MockDeepSeek()
    output = tmp_path / "runs" / "verification.json"

    code = run(evidence_file, api, tmp_path, "--output", str(output))

    out = capsys.readouterr().out
    assert code == 0
    assert len(api.requests) == 3  # only the claims with evidence
    assert "Claims: 5" in out
    assert "Verdicts: 1 supported, 1 contradicted, 2 insufficient evidence" in out
    assert "Not verified: 1" in out
    assert "Failed: 0" in out
    assert "[not_verified: page_unavailable] claim-1 Lello Bookshop" in out
    assert "robots_disallowed" in out
    assert "[supported] claim-2 Lello Bookshop" in out
    assert "  evidence: claim-2-ev-1" in out
    assert "  source:   https://lello.example/" in out
    assert "[contradicted] claim-3 Torre dos Clérigos" in out
    assert "[insufficient_evidence: no_evidence_found] claim-4 Majestic Café" in out
    assert "[insufficient_evidence] claim-5 Majestic Café" in out
    assert API_KEY not in out

    text = output.read_text(encoding="utf-8")
    saved = VerificationFile.model_validate_json(text)
    assert saved.prompt_version == "verification-v1"
    assert saved.model_settings["provider"] == "deepseek"
    assert saved.evidence == make_evidence_file()
    assert [(c.status, c.verdict) for c in saved.claims] == [
        ("not_verified", None),
        ("completed", "supported"),
        ("completed", "contradicted"),
        ("completed", "insufficient_evidence"),
        ("completed", "insufficient_evidence"),
    ]
    assert saved.claims[0].evidence_reason == "robots_disallowed"
    assert saved.claims[1].source_urls == ["https://lello.example/"]
    assert API_KEY not in text


def test_second_run_uses_the_cache(evidence_file: Path, tmp_path: Path) -> None:
    api = MockDeepSeek()

    run(evidence_file, api, tmp_path)
    run(evidence_file, api, tmp_path)

    assert len(api.requests) == 3


def test_no_cache_calls_again(evidence_file: Path, tmp_path: Path) -> None:
    api = MockDeepSeek()

    run(evidence_file, api, tmp_path, "--no-cache")
    run(evidence_file, api, tmp_path, "--no-cache")

    assert len(api.requests) == 6
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize(
    ("response", "label"),
    [
        (httpx.Response(500, json={"error": {"message": "server error"}}), "failed: llm_error"),
        (httpx.Response(200, json=completion({"wrong": "shape"})), "failed: llm_error"),
        (
            httpx.Response(200, json=completion({**ANSWERS["claim-3"], "verdict": "false"})),
            "failed: invalid_verdict",
        ),
        (
            httpx.Response(
                200, json=completion({**ANSWERS["claim-3"], "evidence_ids": ["claim-2-ev-1"]})
            ),
            "failed: other_claim_evidence_id",
        ),
    ],
    ids=["api_error", "invalid_shape", "invalid_verdict", "other_claims_evidence"],
)
def test_failure_for_one_claim(
    response: httpx.Response,
    label: str,
    evidence_file: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "verification.json"
    api = MockDeepSeek(overrides={"claim-3": response})

    code = run(evidence_file, api, tmp_path, "--output", str(output))

    out = capsys.readouterr().out
    assert code == EXIT_VERIFICATION_FAILED
    assert f"[{label}] claim-3 Torre dos Clérigos" in out
    assert "Failed: 1" in out
    assert "Verdicts: 1 supported, 0 contradicted, 2 insufficient evidence" in out
    saved = VerificationFile.model_validate_json(output.read_text(encoding="utf-8"))
    assert saved.claims[2].status == "failed"
    assert saved.claims[2].verdict is None


def test_existing_output_is_refused_before_any_llm_call(
    evidence_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "verification.json"
    output.write_text("keep", encoding="utf-8")
    api = MockDeepSeek()

    code = run(evidence_file, api, tmp_path, "--output", str(output))

    assert code == EXIT_ERROR
    assert "already exists" in capsys.readouterr().err
    assert api.requests == []
    assert output.read_text(encoding="utf-8") == "keep"


def test_overwrite(evidence_file: Path, tmp_path: Path) -> None:
    output = tmp_path / "verification.json"
    output.write_text("old", encoding="utf-8")

    code = run(evidence_file, MockDeepSeek(), tmp_path, "--output", str(output), "--overwrite")

    assert code == 0
    assert VerificationFile.model_validate_json(output.read_text(encoding="utf-8")).claims


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "File not found"),
        ("{not json", "Not an evidence file"),
        (make_evidence_file().pages.model_dump_json(), "Not an evidence file"),
    ],
    ids=["missing", "invalid_json", "pages_file_instead"],
)
def test_invalid_input(
    content: str | None, message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "evidence.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    api = MockDeepSeek()

    code = run(path, api, tmp_path)

    assert code == EXIT_ERROR
    assert message in capsys.readouterr().err
    assert api.requests == []


def test_inconsistent_evidence_file_is_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = make_evidence_file()
    data.claims[1].evidence[0].claim_id = "claim-3"
    path = tmp_path / "evidence.json"
    path.write_text(data.model_dump_json(), encoding="utf-8")
    api = MockDeepSeek()

    code = run(path, api, tmp_path)

    assert code == EXIT_ERROR
    assert "Inconsistent evidence file" in capsys.readouterr().err
    assert api.requests == []


def test_missing_api_key_is_a_clear_error(
    evidence_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def no_key() -> DeepSeekClient:
        raise CLIError("Environment variable ROAMLY_LLM_API_KEY is not set")

    assert main([str(evidence_file)], client_factory=no_key) == EXIT_ERROR
    assert "ROAMLY_LLM_API_KEY" in capsys.readouterr().err
