"""Offline retrieval evaluation (Phase 1): does retrieval keep the evidence? No LLM.

For every selected case with ground-truth quotes, the case's snapshots are chunked
as in the pipeline and the chunks are ranked for the claim. A case is a hit at k when
one of its quotes lies entirely within one of the top k chunks (whitespace runs are
equivalent). This measures retrieval only: it says nothing about verdict accuracy,
which needs `roamly-verify-eval run`.

Variants:

- `single_page`: the Phase 0 baseline sends the whole first snapshot to the model.
  Its "hit" only checks that the quote is in that text, and its context size is the
  whole page.
- `bm25`: the claim's own words only.
- `bm25_expanded`: the claim's words plus the topic words of its claim type (the
  pipeline's default).

Also reported: chunk integrity (quotes that lie whole within one chunk; a quote split
across chunks can never be a hit) and the mean context size at each k.
"""

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict

from roamly.chunking import Chunk, chunk_page
from roamly.evaluation.verification_dataset import (
    LoadedVerificationDataset,
    ReviewStatus,
    VerificationCase,
)
from roamly.evaluation.verification_metrics import Ratio, normalize_space
from roamly.evaluation.verification_runner import Exclusions, select_cases
from roamly.retrieval import BM25Retriever, RetrievalSettings, build_query

Variant = Literal["single_page", "bm25", "bm25_expanded"]
DEFAULT_KS: tuple[int, ...] = (1, 3, 5)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CaseRetrieval(_Model):
    case_id: str
    review_status: ReviewStatus
    claim_type: str
    quotes: int
    quotes_in_one_chunk: int
    chunks_indexed: int
    # Rank of the first chunk containing a quote, per variant (None: not in top max k).
    first_hit_rank: dict[str, int | None]
    top_chunk_ids: dict[str, list[str]]


class VariantMetrics(_Model):
    variant: Variant
    hit_at: dict[int, Ratio]
    mean_reciprocal_rank: float | None
    mean_context_chars: dict[int, float | None]


class RetrievalEvalRun(_Model):
    kind: Literal["retrieval"] = "retrieval"
    run_id: str
    created_at: AwareDatetime
    dataset: str
    dataset_version: str
    dataset_sha256: str
    provisional: bool
    settings: RetrievalSettings
    ks: list[int]
    excluded: Exclusions
    cases_without_quotes: list[str]
    chunk_integrity: Ratio
    variants: list[VariantMetrics]
    cases: list[CaseRetrieval]


def contains_quote(text: str, quotes: Sequence[str]) -> bool:
    haystack = normalize_space(text)
    return any((q := normalize_space(quote)) and q in haystack for quote in quotes)


def _chunks(
    case: VerificationCase, loaded: LoadedVerificationDataset, settings: RetrievalSettings
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for source_id in case.place.source_ids:
        source = loaded.source(source_id)
        chunks += chunk_page(
            text=loaded.snapshots[source_id],
            source_url=str(source.url),
            page_title=source.title,
            place_name=case.claim.place_name,
            settings=settings.chunking,
        )
    return chunks


def evaluate_retrieval(
    loaded: LoadedVerificationDataset,
    *,
    include_pending: bool = False,
    case_ids: Sequence[str] | None = None,
    settings: RetrievalSettings | None = None,
    ks: Sequence[int] = DEFAULT_KS,
    now: datetime | None = None,
) -> RetrievalEvalRun:
    settings = settings or RetrievalSettings()
    ks = sorted(set(ks))
    if not ks or ks[0] < 1:
        raise ValueError("k must be at least 1")
    selected, excluded = select_cases(loaded, include_pending=include_pending, case_ids=case_ids)
    cases = [c for c in selected if c.expected.evidence]
    without_quotes = [c.id for c in selected if not c.expected.evidence]
    retriever = BM25Retriever()
    max_k = ks[-1]

    results: list[CaseRetrieval] = []
    context: dict[str, dict[int, list[int]]] = {v: {k: [] for k in ks} for v in _VARIANTS}
    quotes_total = quotes_whole = 0
    for case in cases:
        quotes = [e.quote for e in case.expected.evidence]
        chunks = _chunks(case, loaded, settings)
        whole = sum(any(contains_quote(c.text, [q]) for c in chunks) for q in quotes)
        quotes_total += len(quotes)
        quotes_whole += whole

        first_rank: dict[str, int | None] = {}
        top_ids: dict[str, list[str]] = {}
        page = loaded.snapshots[case.place.source_ids[0]]
        first_rank["single_page"] = 1 if contains_quote(page, quotes) else None
        top_ids["single_page"] = []
        for k in ks:
            context["single_page"][k].append(len(page))
        for variant, expansion in (("bm25", False), ("bm25_expanded", True)):
            query = build_query(
                case.claim.normalized_statement,
                case.claim.claim_type,
                case.claim.scope,
                expansion=expansion,
                expansion_weight=settings.expansion_weight,
            )
            hits = retriever.retrieve(query, chunks, max_k)
            first_rank[variant] = next(
                (h.rank for h in hits if contains_quote(h.chunk.text, quotes)), None
            )
            top_ids[variant] = [h.chunk.chunk_id for h in hits]
            for k in ks:
                context[variant][k].append(sum(len(h.chunk.text) for h in hits[:k]))
        results.append(
            CaseRetrieval(
                case_id=case.id,
                review_status=case.review.status,
                claim_type=case.claim.claim_type,
                quotes=len(quotes),
                quotes_in_one_chunk=whole,
                chunks_indexed=len(chunks),
                first_hit_rank=first_rank,
                top_chunk_ids=top_ids,
            )
        )

    variants = []
    for variant in _VARIANTS:
        ranks = [r.first_hit_rank[variant] for r in results]
        variants.append(
            VariantMetrics(
                variant=variant,
                hit_at={
                    k: Ratio.of(sum(r is not None and r <= k for r in ranks), len(ranks))
                    for k in ks
                },
                mean_reciprocal_rank=(
                    round(sum(1 / r for r in ranks if r) / len(ranks), 4) if ranks else None
                ),
                mean_context_chars={
                    k: (round(sum(v) / len(v), 1) if v else None)
                    for k, v in context[variant].items()
                },
            )
        )

    created = now or datetime.now(UTC)
    dataset = loaded.dataset
    return RetrievalEvalRun(
        run_id=f"retrieval__{dataset.dataset}__{dataset.version}__{created:%Y%m%dT%H%M%SZ}",
        created_at=created,
        dataset=dataset.dataset,
        dataset_version=dataset.version,
        dataset_sha256=loaded.sha256,
        provisional=any(r.review_status != "reviewed" for r in results),
        settings=settings,
        ks=list(ks),
        excluded=excluded,
        cases_without_quotes=without_quotes,
        chunk_integrity=Ratio.of(quotes_whole, quotes_total),
        variants=variants,
        cases=results,
    )


_VARIANTS: tuple[Variant, ...] = ("single_page", "bm25", "bm25_expanded")


def _ratio(r: Ratio) -> str:
    return "n/a" if r.value is None else f"{r.value:.0%} ({r.numerator}/{r.denominator})"


def render_retrieval_markdown(run: RetrievalEvalRun) -> str:
    lines = [f"# Retrieval evaluation: {run.run_id}", ""]
    if run.provisional:
        lines += [
            "> **PROVISIONAL.** The ground-truth quotes of these cases have not been "
            "reviewed by a person.",
            "",
        ]
    s = run.settings
    lines += [
        f"Dataset {run.dataset} {run.dataset_version} (sha256 `{run.dataset_sha256[:12]}`); "
        f"{len(run.cases)} cases with ground-truth quotes; chunks of about "
        f"{s.chunking.target_chars} (max {s.chunking.max_chars}) characters.",
        "",
        "This measures whether retrieval keeps a ground-truth passage in the context "
        "sent to the model. It is not verdict accuracy.",
        "",
        f"Chunk integrity (quotes that lie whole within one chunk): {_ratio(run.chunk_integrity)}",
        "",
        "| Variant | "
        + " | ".join(f"hit@{k}" for k in run.ks)
        + " | MRR | "
        + " | ".join(f"context chars @{k}" for k in run.ks)
        + " |",
        "| --- | "
        + " | ".join("---" for _ in run.ks)
        + " | --- | "
        + " | ".join("---" for _ in run.ks)
        + " |",
    ]
    for v in run.variants:
        mrr = "n/a" if v.mean_reciprocal_rank is None else f"{v.mean_reciprocal_rank:.2f}"
        chars = [
            "n/a" if v.mean_context_chars[k] is None else f"{v.mean_context_chars[k]:.0f}"
            for k in run.ks
        ]
        lines.append(
            f"| {v.variant} | "
            + " | ".join(_ratio(v.hit_at[k]) for k in run.ks)
            + f" | {mrr} | "
            + " | ".join(chars)
            + " |"
        )
    lines += [
        "",
        "`single_page` sends the whole page, so it always contains the quote; its cost "
        "is the context size.",
        "",
        "## Cases",
        "",
        "| Case | Type | Quotes whole in a chunk | Chunks | First hit: bm25 | bm25_expanded |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for c in run.cases:

        def rank(v: str, c: CaseRetrieval = c) -> str:
            r = c.first_hit_rank[v]
            return "miss" if r is None else str(r)

        lines.append(
            f"| {c.case_id} | {c.claim_type} | {c.quotes_in_one_chunk}/{c.quotes} | "
            f"{c.chunks_indexed} | {rank('bm25')} | {rank('bm25_expanded')} |"
        )
    if run.cases_without_quotes:
        lines += [
            "",
            "Not scored (no ground-truth quote, e.g. expected `insufficient_evidence`): "
            + ", ".join(run.cases_without_quotes),
        ]
    if run.excluded.pending_review:
        lines += ["", "Excluded as pending review: " + ", ".join(run.excluded.pending_review)]
    return "\n".join(lines) + "\n"
