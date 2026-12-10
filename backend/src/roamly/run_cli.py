"""Command-line entry point: run every step from a guide to a Markdown report.

    roamly-run guide.txt --destination "Porto, Portugal" [--run-dir DIR] [--resume]
               [--retrieval multi-page|single-page|agent]

Each step's output is saved in the run directory (default:
`.roamly_runs/<UTC time>-<guide name>/`), so a stopped run can be continued with
`--resume`. Place confirmation is interactive; without a terminal the run stops before
any website is fetched.

Retrieval: "multi-page" (default, or ROAMLY_RETRIEVAL) also reads relevant linked pages
of each official site and retrieves the best chunks per claim; "single-page" reads only
the homepage, as before Phase 1, and serves as the comparison baseline. "agent" (opt-in,
never the default) lets an LLM with tool calling decide, per claim, whether to search,
fetch, and retrieve more pages of the confirmed official site; it makes extra LLM calls
(at most `AgentSettings.max_iterations` per claim) and falls back to multi-page on
failure. Its limits can be lowered with ROAMLY_AGENT_<FIELD> variables, e.g.
ROAMLY_AGENT_MAX_ITERATIONS=3 (see `AgentSettings`); they are recorded in evidence.json.

Exit codes: 0 completed (the report was saved; single claims may still be Not
Verified or Verification Failed); 1 error, with earlier files kept; 3 place
confirmation cancelled; 4 places need confirmation but there is no terminal.
"""

import argparse
import dataclasses
import logging
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from roamly.cli import create_client_from_env
from roamly.places_cli import create_search_from_env
from roamly.report import summarize
from roamly.run_pipeline import (
    RETRIEVAL_ENV,
    RETRIEVAL_MODES,
    ConfirmationCancelled,
    ConfirmationRequired,
    RunError,
    Services,
    default_run_dir,
    retrieval_mode_from_env,
    retrieval_settings,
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
        **retrieval_settings(retrieval_mode_from_env()),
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
    parser.add_argument(
        "--retrieval",
        choices=RETRIEVAL_MODES,
        help=f"multi-page (default, or {RETRIEVAL_ENV}), single-page (homepage only, "
        "the baseline), or agent (tool-calling agent per claim; extra LLM calls); "
        "a resumed run must use the mode it was made with",
    )
    return parser


def main(argv: Sequence[str] | None = None, services: Services | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.resume and args.run_dir is None:
        parser.error("--resume needs --run-dir")
    # Progress lines only; HTTP request logs and token counts stay hidden.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    try:
        services = services or default_services()
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    if args.retrieval is not None:
        try:
            services = dataclasses.replace(services, **retrieval_settings(args.retrieval))
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_ERROR
    run_dir = args.run_dir or default_run_dir(args.guide, datetime.now(UTC))
    print(f"Run directory: {run_dir}")
    if (agent := services.agent) is not None:
        print(
            f"Retrieval: agent (per claim: {agent.max_iterations} LLM turns, "
            f"{agent.max_tool_calls} tool calls, {agent.max_tokens_per_claim} tokens, "
            f"{agent.claim_time_budget_seconds:g} s; {agent.max_pages_per_place} extra pages "
            f"per place; {agent.max_run_tokens} agent tokens per run)"
        )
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
