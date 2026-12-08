import pytest

from roamly.chunking import Chunk, chunk_page
from roamly.retrieval import BM25Retriever, RetrievalSettings, build_query
from roamly.text_terms import fold, tokenize


def chunk(text: str, n: int, title: str | None = None, url: str = "https://t.example/") -> Chunk:
    return Chunk(
        chunk_id=f"ck-{n}",
        place_name="Torre",
        source_url=url,
        page_title=title,
        heading=None,
        text=text,
        char_start=0,
        char_end=len(text),
    )


PORTUGUESE = [
    chunk("Bem-vindo à Torre Exemplo, um monumento barroco no centro da cidade.", 0),
    chunk("Loja\nLivros, postais e lembranças da torre.", 1),
    chunk("Horário\nTodos os dias\n09h00 às 19h00\nÚltima entrada às 18h30", 2),
    chunk("Preços\nBilhete normal: 8 €\nCrianças até 10 anos: grátis", 3),
    chunk("Reservas\nGrupos devem reservar com antecedência.", 4),
    chunk("Notícias\nConcerto de Natal na igreja a 20 de dezembro.", 5),
]


def top(statement: str, claim_type: str, k: int = 3, **kwargs: object) -> list[str]:
    query = build_query(statement, claim_type, **kwargs)  # type: ignore[arg-type]
    return [hit.chunk.chunk_id for hit in BM25Retriever().retrieve(query, PORTUGUESE, k)]


# --- Tokens --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "tokens"),
    [
        ("Horários", ["horario"]),
        ("Opens at 9am", ["open", "9", "0"]),
        ("closes at 7:30 p.m.", ["close", "19", "30"]),
        ("12am to 12pm", ["0", "0", "12", "0"]),
        ("09h00 às 19h00", ["9", "0", "19", "0"]),
        ("09:00 – 19:30", ["9", "0", "19", "30"]),
        ("Bilhetes de entrada", ["bilhete", "entrada"]),
        ("The tower is open", ["tower", "open"]),
        ("Préço €8", ["preco", "8"]),
    ],
)
def test_tokenize(text: str, tokens: list[str]) -> None:
    assert tokenize(text) == tokens


def test_fold_removes_accents_and_case() -> None:
    assert fold("ÚLTIMA Entrada às") == "ultima entrada as"


# --- Ranking ---------------------------------------------------------------------------


def test_shared_words_rank_the_matching_chunk_first() -> None:
    assert top("Last entry (última entrada) is at 18h30.", "opening_hours")[0] == "ck-2"
    assert top("Bilhete normal costs 8 €.", "admission_pricing")[0] == "ck-3"


def test_top_k_and_only_matching_chunks() -> None:
    query = build_query("Groups must book (reservar) in advance.", "reservation")
    hits = BM25Retriever().retrieve(query, PORTUGUESE, 2)

    assert len(hits) <= 2
    assert hits[0].chunk.chunk_id == "ck-4"
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
    assert all(h.score > 0 for h in hits)
    assert "reservar" in hits[0].matched_terms
    assert hits == sorted(hits, key=lambda h: -h.score)


def test_no_match_returns_nothing() -> None:
    query = build_query("Wheelchair users get lifts.", "reservation", expansion=False)

    assert BM25Retriever().retrieve(query, PORTUGUESE, 5) == []
    assert BM25Retriever().retrieve(query, [], 5) == []


def test_ties_keep_page_order() -> None:
    same = [chunk("Horário de verão", 0), chunk("Horário de inverno", 1)]
    hits = BM25Retriever().retrieve(build_query("Horário", "opening_hours"), same, 2)

    assert [h.chunk.chunk_id for h in hits] == ["ck-0", "ck-1"]


def test_page_title_counts_for_its_chunks() -> None:
    chunks = [
        chunk("Todos os dias das 10 às 18.", 0, title="Notícias"),
        chunk("Todos os dias das 10 às 18.", 1, title="Horários"),
    ]
    hits = BM25Retriever().retrieve(build_query("Opening hours", "opening_hours"), chunks, 2)

    assert hits[0].chunk.chunk_id == "ck-1"


# --- Multilingual pages and vocabulary mismatch ------------------------------------


def test_english_claim_on_portuguese_page_needs_query_expansion() -> None:
    claim = "The tower opens daily."

    # Without expansion, no English word occurs on the Portuguese page.
    assert top(claim, "opening_hours", expansion=False) == []
    # The claim type's topic words (horário, todos os dias, ...) find the schedule.
    assert top(claim, "opening_hours")[0] == "ck-2"
    assert top("Tickets must be bought in advance.", "reservation")[0] in ("ck-3", "ck-4")


def test_words_outside_the_topic_lists_still_do_not_match_translations() -> None:
    """A known limitation: lexical retrieval does not translate."""
    chunks = [
        chunk("Acesso para cadeiras de rodas pelo elevador lateral.", 0),
        chunk("Loja de lembranças.", 1),
    ]
    query = build_query("Wheelchair users can use a lift.", "reservation")

    assert BM25Retriever().retrieve(query, chunks, 2) == []


def test_times_in_different_styles_match() -> None:
    hits = BM25Retriever().retrieve(
        build_query("Open until 7pm", "opening_hours", expansion=False), PORTUGUESE, 1
    )

    assert hits[0].chunk.chunk_id == "ck-2"  # "19h00"


def test_retrieval_over_real_chunks_keeps_provenance() -> None:
    text = "Torre\nHorário\nTodos os dias\n09h00 às 19h00\nLoja\nPostais e livros."
    chunks = chunk_page(
        text=text, source_url="https://t.example/h", page_title="Horários", place_name="Torre"
    )
    [hit] = BM25Retriever().retrieve(build_query("Open 9am-7pm", "opening_hours"), chunks, 1)

    assert hit.chunk.source_url == "https://t.example/h"
    assert text[hit.chunk.char_start : hit.chunk.char_end] == hit.chunk.text


def test_settings_bounds() -> None:
    assert RetrievalSettings().top_k == 5
    with pytest.raises(ValueError):
        RetrievalSettings(top_k=0)
