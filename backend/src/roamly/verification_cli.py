"""Command-line entry point: verify claims against their extracted evidence.

Reads a file saved by `roamly-extract-evidence --output`, asks the LLM for a verdict on
each claim that has evidence (cached), validates the output, and prints the counts and
one block per claim. With `--output`, the result is saved as JSON. No website is
accessed and no new evidence is searched for.

Exit codes: 0 success; 1 error; 2 verification failed for at least one claim (the
result is still printed and saved).
"""

import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from roamly.cli import CLIError, create_client_from_env
from roamly.evaluation.dataset import format_validation_error
from roamly.evaluation.predictions import write_json_file
from roamly.evidence_cli import EvidenceFile
from roamly.llm import LLMUsage
from roamly.llm.deepseek import DeepSeekClient
from roamly.verification import (
    DEFAULT_CACHE_DIR,
    ClaimVerification,
    VerificationCache,
    verify_claims,
)
from roamly.verification_prompt import VERIFICATION_PROMPT_VERSION

VERIFICATION_FORMAT_VERSION = 1

EXIT_ERROR = 1
# The result was produced, but verification failed for at least one claim.
EXIT_VERIFICATION_FAILED = 2


class VerificationFile(BaseModel):
    """Saved output of `roamly-verify`."""

    format_version: Literal[1] = VERIFICATION_FORMAT_VERSION
    prompt_version: str
    model_settings: dict[str, object]
    # The evidence file (with pages, places, and claims) the verdicts are based on.
    evidence: EvidenceFile
    claims: list[ClaimVerification]
    # LLM use of this step; None in files written before it was recorded.
    usage: LLMUsage | None = None


def read_evidence_file(path: Path) -> EvidenceFile:
    try:
        content = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise CLIError(f"File not found: {path}") from exc
    except UnicodeDecodeError as exc:
        raise CLIError(f"File is not valid UTF-8 text: {path}") from exc
    except OSError as exc:
        raise CLIError(f"Cannot read {path}: {exc.strerror}") from exc
    try:
        return EvidenceFile.model_validate_json(content)
    except ValidationError as exc:
        raise CLIError(
            f"Not an evidence file (saved by roamly-extract-evidence --output): {path}\n"
            f"{format_validation_error(exc)}"
        ) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="roamly-verify",
        description="Judge each claim against the evidence extracted from official websites.",
    )
    parser.add_argument(
        "evidence", type=Path, help="evidence file saved by roamly-extract-evidence --output"
    )
    parser.add_argument("--output", type=Path, help="also save the result as JSON here")
    parser.add_argument(
        "--overwrite", action="store_true", help="replace the output file if it already exists"
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help=f"directory for cached LLM output (default: {DEFAULT_CACHE_DIR})",
    )
    parser.add_argument("--no-cache", action="store_true", help="do not read or write the cache")
    return parser


def main(
    argv: Sequence[str] | None = None,
    client_factory: Callable[[], DeepSeekClient] = create_client_from_env,
) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        evidence = read_evidence_file(args.evidence)
        if args.output is not None and args.output.exists() and not args.overwrite:
            raise CLIError(f"Output file already exists: {args.output} (use --overwrite)")
        client = client_factory()
        cache = None if args.no_cache else VerificationCache(args.cache_dir, client.settings)
        try:
            claims = verify_claims(
                evidence.pages.places.extraction.claims, evidence.claims, client, cache
            )
        except ValueError as exc:
            raise CLIError(f"Inconsistent evidence file {args.evidence}: {exc}") from exc
        result = VerificationFile(
            prompt_version=VERIFICATION_PROMPT_VERSION,
            model_settings=dict(client.settings),
            evidence=evidence,
            claims=claims,
        )
        if args.output is not None:
            try:
                write_json_file(
                    args.output, result.model_dump_json(indent=2), overwrite=args.overwrite
                )
            except FileExistsError as exc:
                raise CLIError(f"Output file already exists: {args.output}") from exc
    except CLIError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR

    print(format_verification(result))
    if args.output is not None:
        print(f"\nSaved: {args.output}")
    return EXIT_VERIFICATION_FAILED if any(c.status == "failed" for c in claims) else 0


def format_verification(result: VerificationFile) -> str:
    """Counts of verdicts and statuses, then one block per claim."""
    claims = result.claims
    statements = {
        c.id: c.normalized_statement for c in result.evidence.pages.places.extraction.claims
    }

    def count(**fields: str) -> int:
        return sum(all(getattr(c, k) == v for k, v in fields.items()) for c in claims)

    lines = [
        f"Claims: {len(claims)}",
        f"Verdicts: {count(verdict='supported')} supported, "
        f"{count(verdict='contradicted')} contradicted, "
        f"{count(verdict='insufficient_evidence')} insufficient evidence",
        f"Not verified: {count(status='not_verified')}",
        f"Failed: {count(status='failed')}",
        "Verdicts are an LLM's reading of official-website excerpts, checked only for "
        "structure and citations.",
    ]
    for claim in claims:
        label = claim.verdict or claim.status
        if claim.reason is not None:
            label += f": {claim.reason}"
        lines += ["", f"[{label}] {claim.claim_id} {claim.place_name}"]
        lines.append(f"  claim:    {statements.get(claim.claim_id, '')}")
        lines.append(f"  why:      {claim.explanation}")
        if claim.evidence_ids:
            lines.append(f"  evidence: {', '.join(claim.evidence_ids)}")
        for url in claim.source_urls:
            lines.append(f"  source:   {url}")
        if claim.error:
            lines.append(f"  error:    {claim.error}")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
