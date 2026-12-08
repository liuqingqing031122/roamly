"""Builders for small verification evaluation datasets in tests (no network, no LLM)."""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from roamly.evidence import ExtractedEvidence, ExtractedEvidenceList
from roamly.llm import LLMAPIError, StructuredResponse, TokenUsage
from roamly.verification import LLMVerification

SNAPSHOT = (
    "Harbour Museum\n"
    "Opening hours\n"
    "Open daily, 09:00 - 18:00\n"
    "Customer service: Monday to Friday, 10:00 - 16:00\n"
    "Tickets: 12 EUR\n"
)
HOURS = "Open daily, 09:00 - 18:00"
GUIDE = "Visit the Harbour Museum. It is open daily from 9am to 6pm."
EXCERPT = "It is open daily from 9am to 6pm."


def source(source_id: str = "museum-home", text: str = SNAPSHOT, **overrides: Any) -> dict:
    data = {
        "id": source_id,
        "place_name": "Harbour Museum",
        "url": "https://museum.example/",
        "title": "Harbour Museum",
        "retrieved_at": "2026-11-26T10:00:00Z",
        "language": "en",
        "snapshot": f"sources/{source_id}.txt",
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "origin": "test",
    }
    return data | overrides


def case(
    case_id: str = "case-1",
    *,
    verdict: str | None = "supported",
    evidence: list[dict] | None = None,
    status: str = "reviewed",
    claim_type: str = "opening_hours",
    categories: list[str] | None = None,
    resolution: dict | None = None,
    source_ids: list[str] | None = None,
    rationale: str = "The page states the hours.",
    **overrides: Any,
) -> dict:
    if evidence is None:
        evidence = (
            [{"source_id": "museum-home", "quote": HOURS}]
            if verdict != "insufficient_evidence"
            else []
        )
    review: dict[str, Any] = {"status": status, "notes": ""}
    if status == "reviewed":
        review |= {"reviewer": "Tester", "reviewed_at": "2026-12-08"}
    if status == "rejected":
        review["notes"] = "Not a checkable claim."
    data = {
        "id": case_id,
        "categories": categories or ["opening_hours"],
        "input": {
            "guide_text": GUIDE,
            "destination": "Porto, Portugal",
            "origin": "written_for_evaluation",
        },
        "claim": {
            "place_name": "Harbour Museum",
            "claim_type": claim_type,
            "original_excerpt": EXCERPT,
            "normalized_statement": "Harbour Museum is open daily from 9am to 6pm.",
            "scope": ["daily"],
        },
        "place": {
            "confirmed_name": "Harbour Museum",
            "source_ids": source_ids or ["museum-home"],
            "resolution": resolution,
        },
        "expected": {"verdict": verdict, "evidence": evidence, "rationale": rationale},
        "review": review,
    }
    return data | overrides


def write_dataset(
    directory: Path,
    cases: list[dict],
    *,
    sources: list[dict] | None = None,
    texts: dict[str, str] | None = None,
) -> Path:
    """Write dataset.json and its snapshot files; returns the dataset path."""
    sources = sources if sources is not None else [source()]
    texts = texts or {"museum-home": SNAPSHOT}
    for item in sources:
        path = directory / item["snapshot"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(texts[item["id"]].encode("utf-8"))
    data = {
        "dataset": "test_verification",
        "version": "0.0.1",
        "description": "test",
        "ground_truth_policy": "test",
        "sources": sources,
        "cases": cases,
    }
    path = directory / "dataset.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def candidate(
    provider_id: str, name: str = "Harbour Museum", areas: list[str] | None = None
) -> dict:
    return {
        "provider": "nominatim",
        "provider_id": provider_id,
        "name": name,
        "display_name": f"{name}, Porto, Portugal",
        "lat": 41.1,
        "lon": -8.6,
        "areas": areas if areas is not None else ["Porto", "Portugal"],
        "category": "tourism:museum",
        "website": "https://museum.example/",
    }


def evidence_output(*excerpts: str) -> ExtractedEvidenceList:
    return ExtractedEvidenceList(
        results=[ExtractedEvidence(claim_id="claim-1", excerpts=list(excerpts))]
    )


def verdict_output(verdict: str, *evidence_ids: str) -> LLMVerification:
    return LLMVerification(
        claim_id="claim-1",
        verdict=verdict,
        explanation="Judged from the page.",
        evidence_ids=list(evidence_ids),
    )


@dataclass
class ScriptedClient:
    """Answers in order, reports token usage, and can fail on chosen calls."""

    outputs: list[BaseModel | Exception]
    input_tokens: int = 100
    output_tokens: int = 20
    # (response model name, user prompt) of every call, in order.
    calls: list[tuple[str, str]] = field(default_factory=list)
    settings: dict[str, Any] = field(
        default_factory=lambda: {"provider": "fake", "model": "fake-1"}
    )

    def complete_structured[T: BaseModel](
        self, *, system_prompt: str, user_prompt: str, response_model: type[T]
    ) -> StructuredResponse[T]:
        self.calls.append((response_model.__name__, user_prompt))
        if not self.outputs:
            raise AssertionError("unexpected LLM call")
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        assert isinstance(output, response_model)
        return StructuredResponse(
            output=output, usage=TokenUsage(self.input_tokens, self.output_tokens)
        )


def api_error() -> LLMAPIError:
    return LLMAPIError("server error", status_code=500)
