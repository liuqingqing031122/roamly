"""Markdown report of a verification evaluation run (Phase 0).

The report is rendered only from a saved `VerificationEvalRun`, so it can be rebuilt
offline at any time and compared across runs (baseline, RAG, agent, ...). Values
that were not measured are shown as "n/a" with the reason, never as 0.
"""

from roamly.evaluation.verification_metrics import (
    MATRIX_COLUMNS,
    VERDICT_LABELS,
    Ratio,
)
from roamly.evaluation.verification_runner import CaseRun, VerificationEvalRun


def ratio(r: Ratio) -> str:
    if r.value is None:
        return "n/a (0 of 0)"
    return f"{r.value:.1%} ({r.numerator}/{r.denominator})"


def _retrieval(run: VerificationEvalRun) -> str:
    settings = run.config.retrieval
    if settings is None:
        return "single page (first source, whole text)"
    expansion = "with" if settings.query_expansion else "without"
    return f"multi-page {settings.retriever}, top {settings.top_k}, {expansion} query expansion"


def render_markdown(run: VerificationEvalRun) -> str:
    m = run.metrics
    d = run.dataset
    c = run.config
    settings = c.model_settings or {}
    model = (
        f"{settings.get('provider', '?')} / {settings.get('model', '?')}"
        if c.model_settings is not None
        else "not recorded"
    )
    git = (c.git_commit or "not recorded")[:12]
    if c.git_dirty:
        git += " (uncommitted changes)"

    lines = [f"# Verification evaluation: {run.run_id}", ""]
    if run.provisional:
        lines += [
            "> **PROVISIONAL.** This run includes ground truth that has not been reviewed "
            "by a person. Do not use these numbers as a baseline.",
            "",
        ]
    lines += [
        "## Run",
        "",
        "| | |",
        "| --- | --- |",
        f"| Dataset | {d.name} {d.version} (sha256 `{d.sha256[:12]}`) |",
        f"| Dataset cases | {d.cases} total: {d.reviewed} reviewed, {d.pending_review} "
        f"pending review ({d.incomplete} incomplete), {d.rejected} rejected |",
        f"| Scored cases | {m.scored_cases} |",
        f"| Model | {model} |",
        f"| Prompts | {c.evidence_prompt_version}, {c.verification_prompt_version} |",
        f"| Retrieval | {_retrieval(run)} |",
        f"| Code | {git} |",
        f"| Cache | {'enabled' if c.cache_enabled else 'disabled'} |",
        f"| Started | {run.started_at.isoformat()} |",
        "",
        "## Verdicts",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Verdict accuracy | {ratio(m.accuracy)} |",
        f"| Verdict rate (coverage) | {ratio(m.verdict_rate)} |",
        f"| Accuracy when a verdict is given | {ratio(m.selective_accuracy)} |",
        f"| Unable-to-verify rate | {ratio(m.unable_to_verify_rate)} |",
        "",
        "Unable to verify: "
        + ", ".join(f"{k} {v}" for k, v in m.unable_to_verify_breakdown.items())
        + ".",
        "",
        "### Confusion matrix (rows: expected, columns: predicted)",
        "",
        "| expected \\ predicted | " + " | ".join(MATRIX_COLUMNS) + " |",
        "| --- |" + " ---: |" * len(MATRIX_COLUMNS),
    ]
    for label in VERDICT_LABELS:
        row = m.confusion[label]
        lines.append(f"| {label} | " + " | ".join(str(row[col]) for col in MATRIX_COLUMNS) + " |")
    lines += [
        "",
        "No verdict: " + ", ".join(f"{k} {v}" for k, v in m.no_verdict_breakdown.items()) + ".",
        "",
        "### Per verdict",
        "",
        "| Verdict | Precision | Recall |",
        "| --- | --- | --- |",
    ]
    for label, metrics in m.per_label.items():
        lines.append(f"| {label} | {ratio(metrics.precision)} | {ratio(metrics.recall)} |")
    lines += ["", "### Per category", "", "| Category | Accuracy |", "| --- | --- |"]
    for category, metrics in m.by_category.items():
        lines.append(f"| {category} | {ratio(metrics.accuracy)} |")

    e = m.evidence
    r = m.place_resolution
    lines += [
        "",
        "## Evidence and citations",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Evidence retrieval recall | {ratio(e.retrieval_recall)} |",
        f"| Citation support | {ratio(e.citation_support)} |",
        f"| Citation validity | {ratio(e.citation_validity)} |",
        "",
        "## Place resolution (automatic step only)",
        "",
    ]
    if r.checked:
        lines.append(
            f"{r.checked} cases with a recorded place search: {r.auto_correct} resolved "
            f"correctly, {r.auto_wrong} resolved to a wrong place, "
            f"{r.needs_confirmation} left for a person to confirm."
        )
    else:
        lines.append("n/a: no scored case has a recorded place search.")

    u = m.usage
    lat = u.latency
    lines += [
        "",
        "## Usage",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| LLM calls | {u.llm_calls} ({u.cases_without_llm_calls} cases without a call) |",
        f"| Tokens | {u.input_tokens} input, {u.output_tokens} output |",
    ]
    if lat.cases:
        lines.append(
            f"| Latency per case | mean {lat.mean_seconds:.2f} s, median "
            f"{lat.median_seconds:.2f} s, max {lat.max_seconds:.2f} s ({lat.cases} cases) |"
        )
    else:
        lines.append("| Latency per case | n/a (no case made an LLM call) |")
    if u.cost is not None:
        lines.append(
            f"| Estimated cost | ${u.cost.estimated_usd:.4f} at "
            f"${u.cost.input_usd_per_million_tokens}/M input and "
            f"${u.cost.output_usd_per_million_tokens}/M output tokens |"
        )
    else:
        lines.append("| Estimated cost | n/a (no token prices given) |")

    lines += [
        "",
        "## Cases",
        "",
        "| Case | Review | Expected | Predicted | | Detail |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for case in run.cases:
        s = case.score
        mark = "ok" if s.correct else "**wrong**"
        lines.append(
            f"| {case.case_id} | {case.review_status} | {s.expected} | {s.predicted} | "
            f"{mark} | {_cell(case.detail)} |"
        )

    failed = [case for case in run.cases if case.score.predicted in ("failed", "error")]
    lines += ["", "## Failed cases", ""]
    if failed:
        for case in failed:
            message = case.error.message if case.error else _verification_error(case)
            lines.append(f"- {case.case_id}: {case.score.predicted}: {_cell(message)}")
    else:
        lines.append("None.")

    x = run.excluded
    lines += [
        "",
        "## Not scored",
        "",
        f"- Pending review: {_ids(x.pending_review)}",
        f"- Incomplete drafts: {_ids(x.incomplete)}",
        f"- Rejected: {_ids(x.rejected)}",
        f"- Not selected: {_ids(x.not_selected)}",
        "",
        "## Metric status",
        "",
        "- Reliable now (given reviewed cases): verdict accuracy, confusion matrix, verdict "
        "rate, unable-to-verify rate, citation validity, place-resolution outcomes, LLM "
        "calls, tokens, latency.",
        "- Depend on human annotation: evidence retrieval recall and citation support use "
        "the reviewed ground-truth quotes; they are only as complete as those quotes.",
        "- Not computed: cost unless token prices are given; end-to-end latency including "
        "page fetching and place search; confidence intervals (the dataset is too small).",
        "",
        "## Limitations",
        "",
        *(f"- {item}" for item in run.limitations),
    ]
    return "\n".join(lines) + "\n"


def _verification_error(case: CaseRun) -> str:
    v = case.verification
    if v is not None and v.error:
        return v.error
    return case.detail


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def _ids(ids: list[str]) -> str:
    return ", ".join(ids) if ids else "none"
