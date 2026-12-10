"""Rank evidence chunks for one claim (Phase 1). No LLM, no network.

`build_query` turns a claim into a `Query`: the claim's own words (weight 1) plus the
topic words of its claim type (weight `expansion_weight`, see `text_terms`). A
`Retriever` returns the top-k chunks for a query with their scores. `BM25Retriever`
is the only implementation; an embedding or hybrid retriever can implement the same
protocol, using `Query.text`, without changes to the callers.

Known limits of lexical retrieval are documented in `docs/retrieval.md`: words that
are neither in the claim nor in the topic lists only match themselves, so a page in
another language can still be missed.
"""

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from roamly.chunking import Chunk, ChunkSettings
from roamly.text_terms import TOPIC_TERMS, tokenize


class RetrievalSettings(BaseModel):
    """How evidence is retrieved for each claim; recorded with every result."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    retriever: Literal["bm25"] = "bm25"
    top_k: int = Field(default=5, ge=1, le=20)
    query_expansion: bool = True
    expansion_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    chunking: ChunkSettings = ChunkSettings()


@dataclass(frozen=True)
class Query:
    text: str  # the claim text, for retrievers that do not use terms
    terms: dict[str, float] = field(default_factory=dict)  # token -> weight


def build_query(
    statement: str,
    claim_type: str,
    scope: Sequence[str] = (),
    *,
    expansion: bool = True,
    expansion_weight: float = 0.5,
) -> Query:
    text = " ".join([statement, *scope])
    terms = dict.fromkeys(tokenize(text), 1.0)
    if expansion:
        for term in sorted(TOPIC_TERMS.get(claim_type, ())):
            terms.setdefault(term, expansion_weight)
    return Query(text=text, terms=terms)


class ScoredChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    score: float
    rank: int  # 1 = best
    matched_terms: list[str]


class Retriever(Protocol):
    name: str

    def retrieve(self, query: Query, chunks: Sequence[Chunk], top_k: int) -> list[ScoredChunk]:
        """At most `top_k` chunks, best first; only chunks that match the query."""
        ...


class BM25Retriever:
    """Okapi BM25 over the chunks given, with the page title indexed with each chunk.

    The index is built per call: a claim is matched against the chunks of its own
    place only (a few hundred at most), so there is nothing worth persisting.
    Ties keep the chunks' original order, so results are deterministic.
    """

    name = "bm25"

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b

    def retrieve(self, query: Query, chunks: Sequence[Chunk], top_k: int) -> list[ScoredChunk]:
        if not chunks or not query.terms:
            return []
        documents = [Counter(tokenize(f"{c.page_title or ''}\n{c.text}")) for c in chunks]
        lengths = [sum(d.values()) for d in documents]
        average = sum(lengths) / len(lengths) or 1.0
        frequency = Counter(term for d in documents for term in d)
        n = len(documents)
        idf = {
            term: math.log(1 + (n - frequency[term] + 0.5) / (frequency[term] + 0.5))
            for term in query.terms
        }

        scored = []
        for index, (document, length) in enumerate(zip(documents, lengths, strict=True)):
            score, matched = 0.0, []
            for term, weight in query.terms.items():
                tf = document.get(term, 0)
                if not tf:
                    continue
                norm = tf + self.k1 * (1 - self.b + self.b * length / average)
                score += weight * idf[term] * tf * (self.k1 + 1) / norm
                matched.append(term)
            if score > 0:
                scored.append((score, index, matched))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            ScoredChunk(
                chunk=chunks[index], score=round(score, 4), rank=rank, matched_terms=matched
            )
            for rank, (score, index, matched) in enumerate(scored[:top_k], start=1)
        ]


def create_retriever(settings: RetrievalSettings) -> Retriever:
    if settings.retriever == "bm25":
        return BM25Retriever()
    raise ValueError(f"Unknown retriever: {settings.retriever}")  # pragma: no cover


# --- Trace (saved with the evidence, for debugging and evaluation) -----------------


class RetrievalHit(BaseModel):
    # Position in this list: BM25 order, or the agent's submission order (`order`).
    rank: int
    # Rank in the BM25 retrieval that returned the chunk (for the agent: the latest
    # retrieval that showed it). None in files written before it was recorded.
    bm25_rank: int | None = None
    score: float
    chunk_id: str
    source_url: str
    page_title: str | None
    char_start: int
    char_end: int
    matched_terms: list[str]
    # Evidence accepted from this chunk.
    evidence_ids: list[str] = []


class RetrievalTrace(BaseModel):
    """What retrieval saw and chose for one claim."""

    settings: RetrievalSettings
    pages_searched: list[str]  # final URLs of the fetched pages that were chunked
    chunks_indexed: int
    query_terms: list[str]
    hits: list[RetrievalHit]
    # "bm25": hits are the BM25 top-k in rank order; "agent": the chunks the agent
    # submitted, in its order, with `bm25_rank` and `score` from retrieval.
    order: Literal["bm25", "agent"] = "bm25"


def trace_of(
    settings: RetrievalSettings,
    query: Query,
    pages_searched: list[str],
    chunks_indexed: int,
    hits: Sequence[ScoredChunk],
    evidence_by_chunk: dict[str, list[str]] | None = None,
    bm25_ranks: dict[str, int] | None = None,
) -> RetrievalTrace:
    """`bm25_ranks` (chunk id -> BM25 rank) marks hits that are in the agent's order."""
    evidence_by_chunk = evidence_by_chunk or {}
    return RetrievalTrace(
        settings=settings,
        pages_searched=pages_searched,
        chunks_indexed=chunks_indexed,
        query_terms=list(query.terms),
        order="agent" if bm25_ranks is not None else "bm25",
        hits=[
            RetrievalHit(
                rank=hit.rank,
                bm25_rank=(bm25_ranks or {}).get(hit.chunk.chunk_id, hit.rank),
                score=hit.score,
                chunk_id=hit.chunk.chunk_id,
                source_url=hit.chunk.source_url,
                page_title=hit.chunk.page_title,
                char_start=hit.chunk.char_start,
                char_end=hit.chunk.char_end,
                matched_terms=hit.matched_terms,
                evidence_ids=evidence_by_chunk.get(hit.chunk.chunk_id, []),
            )
            for hit in hits
        ],
    )
