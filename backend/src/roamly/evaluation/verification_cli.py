"""Command line for the verification evaluation (Phase 0).

- `roamly-verify-eval check [DATASET]` validates the dataset and its snapshots and
  lists what can be scored. No LLM, no network.
- `roamly-verify-eval run [DATASET]` runs evidence extraction and verification on the
  scorable cases (LLM calls, cached by default) and saves a JSON run file and a
  Markdown report. It states the maximum number of LLM calls first and asks for
  confirmation (or `--yes`); it never runs paid calls silently.
- `roamly-verify-eval report RUN_FILE` renders the Markdown report of a saved run
  again, offline.
- `roamly-verify-eval retrieval [DATASET]` (Phase 1) measures offline whether
  retrieval keeps the ground-truth passages in the top-k chunks. No LLM, no network.

`run --retrieval multi-page` uses multi-page retrieval (BM25 over chunks) instead of
the single-page baseline, so the two can be compared on the same cases.

Logs and errors go to stderr.
"""

import argparse
import logging
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from roamly.cli import CLIError, create_client_from_env
from roamly.evaluation.dataset import DatasetError
from roamly.evaluation.predictions import RunFileError, write_json_file
from roamly.evaluation.retrieval_eval import (
    DEFAULT_KS,
    evaluate_retrieval,
    render_retrieval_markdown,
)
from roamly.evaluation.verification_dataset import (
    PIPELINE_CLAIM_TYPES,
    LoadedVerificationDataset,
    load_verification_dataset,
)
from roamly.evaluation.verification_report import render_markdown
from roamly.evaluation.verification_runner import (
    load_eval_run,
    planned_llm_calls,
    run_verification_evaluation,
    save_eval_run,
    select_cases,
)
from roamly.evidence import DEFAULT_CACHE_DIR as EVIDENCE_CACHE_DIR
from roamly.evidence import EvidenceCache
from roamly.llm import LLMClient
from roamly.retrieval import RetrievalSettings
from roamly.verification import DEFAULT_CACHE_DIR as VERIFICATION_CACHE_DIR
from roamly.verification import VerificationCache

DEFAULT_DATASET = Path("eval_data/verification_v1/dataset.json")
DEFAULT_OUTPUT_DIR = Path("eval_runs")

EXIT_ERROR = 1
# The run was saved, but at least one case failed or raised an error.
EXIT_CASES_FAILED = 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="roamly-verify-eval", description="Evaluate claim verification on a dataset."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser("check", help="validate the dataset (no LLM calls)")
    check.add_argument("dataset", type=Path, nargs="?", default=DEFAULT_DATASET)

    run = commands.add_parser("run", help="run the evaluation (calls the LLM)")
    run.add_argument("dataset", type=Path, nargs="?", default=DEFAULT_DATASET)
    run.add_argument(
        "--include-pending",
        action="store_true",
        help="also score unreviewed cases; the whole run is then marked PROVISIONAL",
    )
    run.add_argument(
        "--case", dest="case_ids", action="append", metavar="ID", help="run only this case"
    )
    run.add_argument("--no-cache", action="store_true", help="do not read or write LLM caches")
    run.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"directory for the run file and report (default: {DEFAULT_OUTPUT_DIR})",
    )
    run.add_argument(
        "--input-price", type=float, metavar="USD", help="USD per million input tokens"
    )
    run.add_argument(
        "--output-price", type=float, metavar="USD", help="USD per million output tokens"
    )
    run.add_argument("--yes", action="store_true", help="do not ask before making LLM calls")
    run.add_argument(
        "--retrieval",
        choices=("single-page", "multi-page"),
        default="single-page",
        help="single-page: the Phase 0 baseline (default); multi-page: BM25 over chunks",
    )
    run.add_argument("--top-k", type=int, default=RetrievalSettings().top_k, metavar="K")

    retrieval = commands.add_parser(
        "retrieval", help="measure retrieval of ground-truth passages (offline, no LLM)"
    )
    retrieval.add_argument("dataset", type=Path, nargs="?", default=DEFAULT_DATASET)
    retrieval.add_argument(
        "--include-pending",
        action="store_true",
        help="also use unreviewed cases; the result is then marked PROVISIONAL",
    )
    retrieval.add_argument(
        "--k", dest="ks", type=int, action="append", metavar="K", help="k for hit@k (repeatable)"
    )
    retrieval.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"directory for the JSON and Markdown result (default: {DEFAULT_OUTPUT_DIR})",
    )

    report = commands.add_parser("report", help="render the report of a saved run (offline)")
    report.add_argument("run_file", type=Path)
    return parser


def main(
    argv: Sequence[str] | None = None,
    client_factory: Callable[[], LLMClient] = create_client_from_env,
    input_fn: Callable[[str], str] = input,
    interactive: Callable[[], bool] = lambda: sys.stdin.isatty(),
) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        if args.command == "check":
            print(format_check(load_verification_dataset(args.dataset)))
            return 0
        if args.command == "report":
            run = load_eval_run(args.run_file)
            path = args.run_file.with_suffix(".md")
            write_json_file(path, render_markdown(run).rstrip("\n"), overwrite=True)
            print(path)
            return 0
        if args.command == "retrieval":
            return _retrieval(args)
        return _run(args, client_factory, input_fn, interactive)
    except (CLIError, DatasetError, RunFileError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR


def _run(
    args: argparse.Namespace,
    client_factory: Callable[[], LLMClient],
    input_fn: Callable[[str], str],
    interactive: Callable[[], bool],
) -> int:
    if (args.input_price is None) != (args.output_price is None):
        raise CLIError("Give both --input-price and --output-price, or neither")
    loaded = load_verification_dataset(args.dataset)
    try:
        cases, _ = select_cases(
            loaded, include_pending=args.include_pending, case_ids=args.case_ids
        )
    except ValueError as exc:
        raise CLIError(str(exc)) from exc
    if not cases:
        raise CLIError(
            "No case can be scored: no case is reviewed yet. Review cases in the dataset "
            "(see docs/verification_evaluation.md), or use --include-pending for a "
            "provisional run."
        )

    retrieval = RetrievalSettings(top_k=args.top_k) if args.retrieval == "multi-page" else None
    calls = planned_llm_calls(cases, loaded, retrieval)
    print(
        f"{len(cases)} cases selected"
        + (" (PROVISIONAL: includes unreviewed cases)" if args.include_pending else "")
        + f"; up to {calls} LLM calls"
        + (" (fewer with cache hits)." if not args.no_cache else "."),
        file=sys.stderr,
    )
    if calls and not args.yes:
        if not interactive():
            raise CLIError("This run makes paid LLM calls. Pass --yes to confirm.")
        if input_fn("Continue? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Cancelled; no LLM call was made.", file=sys.stderr)
            return 0

    client = client_factory()
    settings: dict[str, Any] | None = getattr(client, "settings", None)
    evidence_cache = verification_cache = None
    if not args.no_cache and settings is not None:
        evidence_cache = EvidenceCache(EVIDENCE_CACHE_DIR, settings)
        verification_cache = VerificationCache(VERIFICATION_CACHE_DIR, settings)

    run = run_verification_evaluation(
        loaded,
        client,
        model_settings=settings,
        include_pending=args.include_pending,
        case_ids=args.case_ids,
        evidence_cache=evidence_cache,
        verification_cache=verification_cache,
        input_price=args.input_price,
        output_price=args.output_price,
        retrieval=retrieval,
    )
    json_path = args.output_dir / f"{run.run_id}.json"
    save_eval_run(run, json_path)
    md_path = json_path.with_suffix(".md")
    write_json_file(md_path, render_markdown(run).rstrip("\n"), overwrite=True)

    m = run.metrics
    accuracy = "n/a" if m.accuracy.value is None else f"{m.accuracy.value:.1%}"
    print(
        f"Accuracy {accuracy} on {m.scored_cases} cases"
        + (" (PROVISIONAL)" if run.provisional else ""),
        file=sys.stderr,
    )
    print(json_path)
    print(md_path)
    failed = m.no_verdict_breakdown["failed"] + m.no_verdict_breakdown["error"]
    return EXIT_CASES_FAILED if failed else 0


def _retrieval(args: argparse.Namespace) -> int:
    loaded = load_verification_dataset(args.dataset)
    try:
        result = evaluate_retrieval(
            loaded, include_pending=args.include_pending, ks=args.ks or DEFAULT_KS
        )
    except ValueError as exc:
        raise CLIError(str(exc)) from exc
    if not result.cases:
        raise CLIError(
            "No case with ground-truth quotes can be scored: no case is reviewed yet. "
            "Use --include-pending for a provisional result."
        )
    json_path = args.output_dir / f"{result.run_id}.json"
    write_json_file(json_path, result.model_dump_json(indent=2))
    markdown = render_retrieval_markdown(result)
    write_json_file(json_path.with_suffix(".md"), markdown.rstrip("\n"), overwrite=True)
    print(markdown)
    print(json_path)
    return 0


def format_check(loaded: LoadedVerificationDataset) -> str:
    """A summary of the dataset: versions, review state, categories, and every case."""
    dataset = loaded.dataset
    cases = dataset.cases
    status = Counter(case.review.status for case in cases)
    categories = Counter(c for case in cases for c in case.categories)
    expected = Counter(case.expected.verdict or "unlabelled" for case in cases)
    unsupported = sum(case.claim.claim_type not in PIPELINE_CLAIM_TYPES for case in cases)
    scorable, _ = select_cases(loaded)
    lines = [
        f"Dataset:  {dataset.dataset} {dataset.version} (sha256 {loaded.sha256[:12]})",
        f"Sources:  {len(dataset.sources)} snapshots, all hashes verified",
        f"Cases:    {len(cases)} ({status['reviewed']} reviewed, "
        f"{status['pending_review']} pending review, {status['rejected']} rejected)",
        f"Scorable: {len(scorable)} reviewed cases",
        f"Drafts:   {len(loaded.incomplete)} incomplete pending cases",
        "Expected: " + ", ".join(f"{k} {v}" for k, v in sorted(expected.items())),
        "Category: " + ", ".join(f"{k} {v}" for k, v in sorted(categories.items())),
        f"Types:    {unsupported} cases with a claim type the pipeline does not check yet",
        "",
    ]
    width = max(len(case.id) for case in cases)
    for case in cases:
        verdict = case.expected.verdict or "-"
        note = ""
        if case.id in loaded.incomplete:
            note = "  incomplete: " + "; ".join(loaded.incomplete[case.id])
        lines.append(
            f"{case.id:<{width}}  {case.review.status:<14}  {verdict:<21}  "
            f"{','.join(case.categories)}{note}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
