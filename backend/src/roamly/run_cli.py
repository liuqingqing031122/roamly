"""Command-line entry point: run every step from a guide to a Markdown report.

    roamly-run guide.txt --destination "Porto, Portugal" [--run-dir DIR] [--resume]

Each step's output is saved in the run directory (default:
`.roamly_runs/<UTC time>-<guide name>/`), so a stopped run can be continued with
`--resume`. Place confirmation is interactive; without a terminal the run stops before
any website is fetched.

Exit codes: 0 completed (the report was saved; single claims may still be Not
Verified or Verification Failed); 1 error, with earlier files kept; 3 place
confirmation cancelled; 4 places need confirmation but there is no terminal.
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from roamly.cli import create_client_from_env
from roamly.places_cli import create_search_from_env
from roamly.report import summarize
from roamly.run_pipeline import (
    ConfirmationCancelled,
    ConfirmationRequired,
    RunError,
    Services,
    default_run_dir,
    run_pipeline,
)
from roamly.web_fetch_cli import create_fetcher

EXIT_ERROR = 1
EXIT_CANCELLED = 3
EXIT_CONFIRMATION_REQUIRED = 4


def default_services() -> Services:
    return Services(
        client_factory=create_client_from_env,
        search_factory=create_search_from_env,
        fetcher_factory=create_fetcher,
        interactive=sys.stdin.isatty(),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="roamly-run",
        description="Check a travel guide end to end and write a Markdown report.",
    )
    parser.add_argument("guide", type=Path, help="path to a UTF-8 .txt travel guide")
    parser.add_argument(
        "--destination", required=True, help='where the guide is about, e.g. "Porto, Portugal"'
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        help="directory for this run's files (default: .roamly_runs/<UTC time>-<guide name>)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue the run in --run-dir, reusing every step whose files are consistent",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="do not read or write any step's cache"
    )
    return parser


def main(argv: Sequence[str] | None = None, services: Services | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.resume and args.run_dir is None:
        parser.error("--resume needs --run-dir")
    # Progress lines only; HTTP request logs and token counts stay hidden.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    services = services or default_services()
    run_dir = args.run_dir or default_run_dir(args.guide, datetime.now(UTC))
    print(f"Run directory: {run_dir}")
    try:
        result = run_pipeline(
            args.guide,
            args.destination,
            run_dir,
            services,
            resume=args.resume,
            use_cache=not args.no_cache,
        )
    except ConfirmationCancelled as exc:
        print(f"\nStopped: {exc}", file=sys.stderr)
        return EXIT_CANCELLED
    except ConfirmationRequired as exc:
        print(f"\nStopped: {exc}", file=sys.stderr)
        return EXIT_CONFIRMATION_REQUIRED
    except RunError as exc:
        print(f"\nerror: {exc}", file=sys.stderr)
        if run_dir.exists():
            print(f"Files written so far are kept in {run_dir}", file=sys.stderr)
        return EXIT_ERROR

    summary = summarize(result.verification)
    print(
        "\n".join(
            [
                "",
                "Pipeline completed.",
                f"Run directory:       {result.run_dir}",
                f"Report:              {result.report_path}",
                f"Total claims:        {summary.total}",
                f"Supported:           {summary.supported}",
                f"Contradicted:        {summary.contradicted}",
                f"Unable to Verify:    {summary.unable_to_verify}",
                f"Not Verified:        {summary.not_verified}",
                f"Verification Failed: {summary.failed}",
            ]
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
