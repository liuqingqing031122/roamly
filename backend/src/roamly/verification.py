"""Claim verification against official-website evidence (M4).

For every claim whose evidence extraction (M3.2) found excerpts, the LLM judges the
claim against that claim's own evidence only and returns a verdict, a short
explanation, and the evidence ids it relied on. Deterministic code checks the
structure and the references (claim id, verdict value, non-empty explanation, cited
ids that exist and belong to this claim); it cannot check that the judgement is right.

Claims without evidence are never sent to the LLM:

- evidence `none_found` (the page was checked): `completed`, `insufficient_evidence`.
- evidence `page_unavailable` or `failed` (nothing was checked): `not_verified`,
  without a verdict, keeping the upstream reason.

`insufficient_evidence` never means that a claim is false.
"""

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Self, get_args

from pydantic import BaseModel, Field, ValidationError, model_validator

from roamly.domain import Claim, Evidence
from roamly.evaluation.predictions import write_json_file
from roamly.evidence import ClaimEvidence, EvidenceReason, EvidenceStatus
from roamly.llm import LLMClient, LLMError
from roamly.verification_prompt import (
    VERIFICATION_PROMPT_VERSION,
    VERIFICATION_SYSTEM_PROMPT,
    build_verification_user_prompt,
)
from roamly.web_fetch import FetchReason

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path(".roamly_cache/verification")
CACHE_FORMAT_VERSION = 1

FactVerdict = Literal["supported", "contradicted", "insufficient_evidence"]
VERDICTS: tuple[str, ...] = get_args(FactVerdict)


# --- LLM output (untrusted) -----------------------------------------------------


class LLMVerification(BaseModel):
    """The LLM's judgement of one claim, before validation.

    `verdict` is a plain string so that an unknown value reaches deterministic
    validation (and is reported as `invalid_verdict`); the schema shown to the model
    still lists the allowed values.
    """

    claim_id: str
    verdict: str = Field(json_schema_extra={"enum": list(VERDICTS)})
    explanation: str
    evidence_ids: list[str]


# --- Validated result -----------------------------------------------------------

VerificationStatus = Literal["completed", "not_verified", "failed"]
VerificationReason = Literal[
    # completed without an LLM call: the page was checked and had no evidence
    "no_evidence_found",
    # not_verified: there was nothing to check
    "page_unavailable",
    "evidence_extraction_failed",
    # failed: no trustworthy verdict
    "llm_error",
    "wrong_claim_id",
    "invalid_verdict",
    "empty_explanation",
    "unknown_evidence_id",
    "other_claim_evidence_id",
    "missing_evidence_ids",
]
_NOT_VERIFIED_REASONS = ("page_unavailable", "evidence_extraction_failed")


class ClaimVerification(BaseModel):
    """The verification outcome for one claim.

    `status` describes the process, `verdict` the facts:

    - completed: a verdict exists. `reason` is None when the LLM judged the claim and
      `no_evidence_found` when the page had no evidence (no LLM call).
    - not_verified: no evidence could be checked (no page, or evidence extraction
      failed); no verdict. `evidence_status` and `evidence_reason` keep the cause.
    - failed: the LLM call or the validation of its output failed; no verdict.
    """

    claim_id: str
    place_name: str
    status: VerificationStatus
    verdict: FactVerdict | None = None
    reason: VerificationReason | None = None
    explanation: str
    # The evidence the verdict relies on (validated ids of this claim) and their URLs.
    evidence_ids: list[str] = []
    source_urls: list[str] = []
    # The M3.2 outcome for this claim.
    evidence_status: EvidenceStatus
    evidence_reason: EvidenceReason | FetchReason | None = None
    error: str | None = None
    # The LLM output that failed validation, kept for analysis.
    rejected_output: LLMVerification | None = None

    @model_validator(mode="after")
    def check_consistency(self) -> Self:
        if (self.verdict is not None) != (self.status == "completed"):
            raise ValueError("A verdict is present if and only if the status is 'completed'")
        if self.verdict in ("supported", "contradicted") and not self.evidence_ids:
            raise ValueError(f"A {self.verdict!r} verdict requires at least one evidence id")
        if self.reason == "no_evidence_found" and self.verdict != "insufficient_evidence":
            raise ValueError("Reason 'no_evidence_found' requires 'insufficient_evidence'")
        allowed = {
            "completed": (None, "no_evidence_found"),
            "not_verified": _NOT_VERIFIED_REASONS,
        }.get(self.status)
        if allowed is not None and self.reason not in allowed:
            raise ValueError(f"Status {self.status!r} does not fit reason {self.reason!r}")
        if self.status == "failed" and (
            self.reason is None or self.reason in (*_NOT_VERIFIED_REASONS, "no_evidence_found")
        ):
            raise ValueError(f"Status 'failed' does not fit reason {self.reason!r}")
        if self.status == "failed" and not self.error:
            raise ValueError("A failed verification needs an error message")
        if not self.explanation.strip():
            raise ValueError("The explanation must not be empty")
        return self


# --- Cache ----------------------------------------------------------------------


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class VerificationCache:
    """Stores LLM output (`LLMVerification`) that passed validation, one file per prompt.

    The key covers the prompt version and text, the response schema, the model
    settings, and the full user prompt (the claim with its scope and every evidence id,
    URL, and excerpt), so a change to any of them is a miss. Validation runs again on
    every hit. Failed calls and output that fails validation are never stored.
    """

    def __init__(
        self,
        directory: Path,
        model_settings: Mapping[str, Any],
        *,
        prompt_version: str = VERIFICATION_PROMPT_VERSION,
        system_prompt: str = VERIFICATION_SYSTEM_PROMPT,
    ) -> None:
        self.directory = directory
        self.model_settings = dict(model_settings)
        self.prompt_version = prompt_version
        self.system_prompt = system_prompt
        self.hits = 0  # responses served from this cache

    def key_fields(self, user_prompt: str) -> dict[str, Any]:
        schema = json.dumps(LLMVerification.model_json_schema(), sort_keys=True)
        return {
            "cache_format": CACHE_FORMAT_VERSION,
            "prompt_version": self.prompt_version,
            "system_prompt_sha256": _sha256(self.system_prompt),
            "response_schema_sha256": _sha256(schema),
            "model_settings": self.model_settings,
            "user_prompt_sha256": _sha256(user_prompt),
        }

    def path(self, user_prompt: str) -> Path:
        key = _sha256(json.dumps(self.key_fields(user_prompt), sort_keys=True))
        return self.directory / f"{key}.json"

    def get(self, user_prompt: str) -> LLMVerification | None:
        path = self.path(user_prompt)
        if not path.exists():
            return None
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            output = LLMVerification.model_validate(entry["output"])
        except (OSError, ValueError, KeyError, TypeError, ValidationError) as exc:
            logger.warning("Ignoring unreadable verification cache entry %s: %s", path.name, exc)
            return None
        self.hits += 1
        return output

    def put(self, user_prompt: str, output: LLMVerification) -> None:
        entry = {
            "key_fields": self.key_fields(user_prompt),
            "created_at": datetime.now(UTC).isoformat(),
            "output": output.model_dump(mode="json"),
        }
        content = json.dumps(entry, indent=2, ensure_ascii=False)
        write_json_file(self.path(user_prompt), content, overwrite=True)


# --- Verification ---------------------------------------------------------------


def verify_claims(
    claims: Sequence[Claim],
    evidence: Sequence[ClaimEvidence],
    client: LLMClient,
    cache: VerificationCache | None = None,
) -> list[ClaimVerification]:
    """One `ClaimVerification` per claim, in claim order.

    Each claim is judged only against its own evidence. Raises `ValueError` if the
    evidence records do not match the claims one to one. An LLM failure affects only
    that claim; other exceptions propagate.
    """
    by_claim = _check_inputs(claims, evidence)
    owner = {item.id: record.claim_id for record in evidence for item in record.evidence}
    return [_verify(claim, by_claim[claim.id], owner, client, cache) for claim in claims]


def _check_inputs(
    claims: Sequence[Claim], evidence: Sequence[ClaimEvidence]
) -> dict[str, ClaimEvidence]:
    by_claim: dict[str, ClaimEvidence] = {}
    for record in evidence:
        if record.claim_id in by_claim:
            raise ValueError(f"Several evidence records for claim {record.claim_id!r}")
        for item in record.evidence:
            if item.claim_id != record.claim_id:
                raise ValueError(
                    f"Evidence {item.id!r} belongs to claim {item.claim_id!r}, "
                    f"but is listed under claim {record.claim_id!r}"
                )
        by_claim[record.claim_id] = record
    claim_ids = {claim.id for claim in claims}
    if missing := [claim.id for claim in claims if claim.id not in by_claim]:
        raise ValueError(f"No evidence record for claims: {', '.join(missing)}")
    if unknown := [claim_id for claim_id in by_claim if claim_id not in claim_ids]:
        raise ValueError(f"Evidence records for unknown claims: {', '.join(unknown)}")
    seen: set[str] = set()
    for record in evidence:
        for item in record.evidence:
            if item.id in seen:
                raise ValueError(f"Duplicate evidence id {item.id!r}")
            seen.add(item.id)
    return by_claim


def _verify(
    claim: Claim,
    record: ClaimEvidence,
    owner: Mapping[str, str],
    client: LLMClient,
    cache: VerificationCache | None,
) -> ClaimVerification:
    base: dict[str, Any] = {
        "claim_id": claim.id,
        "place_name": claim.place_name,
        "evidence_status": record.status,
        "evidence_reason": record.reason,
    }
    if record.status == "none_found":
        return ClaimVerification(
            **base,
            status="completed",
            verdict="insufficient_evidence",
            reason="no_evidence_found",
            explanation=(
                "No relevant passage was found on the official page that was checked, "
                "so the claim can be neither supported nor contradicted."
            ),
        )
    if record.status in ("page_unavailable", "failed"):
        unavailable = record.status == "page_unavailable"
        cause = f" ({record.reason})" if record.reason else ""
        return ClaimVerification(
            **base,
            status="not_verified",
            reason="page_unavailable" if unavailable else "evidence_extraction_failed",
            explanation=(
                f"Not verified: no official page was available{cause}."
                if unavailable
                else f"Not verified: evidence extraction failed{cause}."
            ),
        )

    user_prompt = build_verification_user_prompt(claim, record.evidence)
    cached = cache.get(user_prompt) if cache is not None else None
    if cached is not None:
        logger.info("Verification cache hit for %s", claim.id)
        output = cached
    else:
        try:
            response = client.complete_structured(
                system_prompt=VERIFICATION_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                response_model=LLMVerification,
            )
        except LLMError as exc:
            return ClaimVerification(
                **base,
                status="failed",
                reason="llm_error",
                explanation="Verification failed; there is no verdict.",
                error=f"LLM call failed: {exc}",
            )
        logger.info(
            "LLM call for %s used %d input and %d output tokens",
            claim.id,
            response.usage.input_tokens,
            response.usage.output_tokens,
        )
        output = response.output

    problem = _validate(output, claim.id, record.evidence, owner)
    if problem is not None:
        reason, error = problem
        return ClaimVerification(
            **base,
            status="failed",
            reason=reason,
            explanation="Verification failed; the LLM output was rejected.",
            error=error,
            rejected_output=output,
        )
    if cache is not None and cached is None:
        try:
            cache.put(user_prompt, output)
        except OSError as exc:
            logger.warning("Could not write verification cache: %s", exc)

    evidence_ids = list(dict.fromkeys(output.evidence_ids))
    urls = {item.id: str(item.source_url) for item in record.evidence}
    return ClaimVerification(
        **base,
        status="completed",
        verdict=output.verdict,  # one of VERDICTS, checked by _validate
        explanation=output.explanation.strip(),
        evidence_ids=evidence_ids,
        source_urls=list(dict.fromkeys(urls[i] for i in evidence_ids)),
    )


def _validate(
    output: LLMVerification,
    claim_id: str,
    evidence: Sequence[Evidence],
    owner: Mapping[str, str],
) -> tuple[VerificationReason, str] | None:
    """The reason and message if the output is unusable; None if it is valid."""
    if output.claim_id != claim_id:
        return "wrong_claim_id", f"The LLM answered for claim {output.claim_id!r}"
    if output.verdict not in VERDICTS:
        return "invalid_verdict", f"Unknown verdict {output.verdict!r}"
    if not output.explanation.strip():
        return "empty_explanation", "The LLM returned an empty explanation"
    own = {item.id for item in evidence}
    for evidence_id in output.evidence_ids:
        if evidence_id in own:
            continue
        if evidence_id in owner:
            return (
                "other_claim_evidence_id",
                f"Evidence {evidence_id!r} belongs to claim {owner[evidence_id]!r}",
            )
        return "unknown_evidence_id", f"Unknown evidence id {evidence_id!r}"
    if output.verdict in ("supported", "contradicted") and not output.evidence_ids:
        return "missing_evidence_ids", f"A {output.verdict!r} verdict cites no evidence"
    return None
