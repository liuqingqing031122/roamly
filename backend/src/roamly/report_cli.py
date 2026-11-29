"""Command-line entry point: write a Markdown report from a verification file.

Reads a file saved by `roamly-verify --output`. No LLM is called, no website is
accessed, and no API key is needed. Without `--output` the report is printed;
with it, the report is saved as UTF-8 and a short summary is printed.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from roamly.cli import CLIError
from roamly.evaluation.dataset import format_validation_error
from roamly.evaluation.predictions import write_json_file
from roamly.report import ReportError, render_report, summarize
from roamly.verification_cli import VerificationFile

EXIT_ERROR = 1


def read_verification_file(path: Path) -> VerificationFile:
    try:
        content = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise CLIError(f"File not found: {path}") from exc
    except UnicodeDecodeError as exc:
        raise CLIError(f"File is not valid UTF-8 text: {path}") from exc
    except OSError as exc:
        raise CLIError(f"Cannot read {path}: {exc.strerror}") from exc
    try:
        return VerificationFile.model_validate_json(content)
    except ValidationError as exc:
        raise CLIError(
            f"Not a verification file (saved by roamly-verify --output): {path}\n"
            f"{format_validation_error(exc)}"
        ) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="roamly-report",
        description="Write a Markdown verification report from a roamly-verify output file.",
    )
    parser.add_argument(
        "verification", type=Path, help="verification file saved by roamly-verify --output"
    )
    parser.add_argument("--output", type=Path, help="save the Markdown report here")
    parser.add_argument(
        "--overwrite", action="store_true", help="replace the output file if it already exists"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = read_verification_file(args.verification)
        if args.output is not None and args.output.exists() and not args.overwrite:
            raise CLIError(f"Output file already exists: {args.output} (use --overwrite)")
        try:
            report = render_report(result)
        except ReportError as exc:
            raise CLIError(f"Inconsistent verification file {args.verification}: {exc}") from exc
        if args.output is not None:
            try:
                # Writes UTF-8 atomically and never replaces a file without --overwrite.
                write_json_file(args.output, report.rstrip("\n"), overwrite=args.overwrite)
            except FileExistsError as exc:
                raise CLIError(f"Output file already exists: {args.output}") from exc
    except CLIError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR

    if args.output is None:
        print(report, end="")
        return 0
    summary = summarize(result)
    print(
        f"Claims: {summary.total} ({summary.supported} supported, "
        f"{summary.contradicted} contradicted, {summary.unable_to_verify} unable to verify, "
        f"{summary.not_verified} not verified, {summary.failed} verification failed)"
    )
    print(f"Saved: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
