import pytest

from roamly.chunking import (
    ChunkSettings,
    chunk_page,
    chunk_spans,
    is_data_line,
    is_heading_line,
)

SMALL = ChunkSettings(target_chars=100, max_chars=200)

PAGE = "\n".join(
    [
        "Torre Exemplo",
        "Um monumento barroco no centro da cidade, com vista sobre o rio e a cidade antiga.",
        "Horário",
        "Todos os dias",
        "09h00 às 19h00",
        "Última entrada às 18h30",
        "exceto 25 de dezembro e 1 de janeiro",
        "Preços",
        "Bilhete normal: 8 €",
        "Crianças até 10 anos: grátis",
        "Seniores: 5 €",
        "Notícias",
        "A torre recebeu um prémio de arquitetura pela recente obra de restauro da fachada.",
    ]
)


def chunks(text: str = PAGE, settings: ChunkSettings = SMALL):  # type: ignore[no-untyped-def]
    return chunk_page(
        text=text,
        source_url="https://torre.example/pt/horarios",
        page_title="Horários | Torre Exemplo",
        place_name="Torre Exemplo",
        settings=settings,
    )


@pytest.mark.parametrize(
    ("line", "heading", "data"),
    [
        ("Horários", True, False),
        ("Opening hours:", True, False),
        ("Todos os dias", True, False),  # short, and "dias" is not a day name
        ("Segunda a Sábado", False, True),
        ("09h00 às 19h00", False, True),
        ("Bilhete normal: 8 €", False, True),
        ("Explore os dois pisos da livraria.", False, False),
        (
            "A very long line that goes on and on and on and is certainly not a heading",
            False,
            False,
        ),
    ],
)
def test_line_kinds(line: str, heading: bool, data: bool) -> None:
    assert is_heading_line(line) is heading
    assert is_data_line(line) is data


def test_chunks_are_exact_spans_of_the_page_with_provenance() -> None:
    result = chunks()

    assert len(result) > 1
    for chunk in result:
        assert PAGE[chunk.char_start : chunk.char_end] == chunk.text
        assert chunk.source_url == "https://torre.example/pt/horarios"
        assert chunk.page_title == "Horários | Torre Exemplo"
        assert chunk.place_name == "Torre Exemplo"
    # Together they cover every line, in order, without overlap.
    assert "\n".join(c.text for c in result) == PAGE


def test_schedule_and_its_exception_stay_together() -> None:
    result = chunks()

    [hours] = [c for c in result if "09h00 às 19h00" in c.text]
    assert "Horário\nTodos os dias\n09h00 às 19h00\nÚltima entrada às 18h30" in hours.text
    assert "exceto 25 de dezembro e 1 de janeiro" in hours.text


def test_price_list_stays_together_with_its_heading() -> None:
    [prices] = [c for c in chunks() if "Bilhete normal" in c.text]

    assert "Preços\nBilhete normal: 8 €\nCrianças até 10 anos: grátis\nSeniores: 5 €" in prices.text
    assert prices.heading == "Preços"


def test_chunk_ids_are_stable_and_unique() -> None:
    first, second = chunks(), chunks()

    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert len({c.chunk_id for c in first}) == len(first)
    other_page = chunk_page(
        text=PAGE, source_url="https://torre.example/en/", page_title=None, place_name="T",
        settings=SMALL,
    )  # fmt: skip
    assert not {c.chunk_id for c in first} & {c.chunk_id for c in other_page}


def test_small_pages_become_one_chunk_with_default_settings() -> None:
    [only] = chunks(settings=ChunkSettings())

    assert only.text == PAGE and only.char_start == 0


def test_long_section_is_split_on_line_boundaries() -> None:
    lines = ["Horário"] + [f"Dia {n}: 09h00 às 19h00" for n in range(1, 40)]
    text = "\n".join(lines)
    result = chunks(text)

    assert all(len(c.text) <= SMALL.max_chars for c in result)
    assert all(c.heading == "Horário" for c in result)  # the section's heading is kept
    assert "\n".join(c.text for c in result) == text


def test_single_overlong_line_is_split_by_characters() -> None:
    text = "x" * 450
    spans = chunk_spans(text, SMALL)

    assert [(s, e) for s, e, _ in spans] == [(0, 200), (200, 400), (400, 450)]


def test_blank_lines_and_empty_text() -> None:
    assert chunk_spans("") == []
    [chunk] = chunks("Título\n\nTexto do corpo da página.")
    assert chunk.text == "Título\n\nTexto do corpo da página."


def test_settings_validation() -> None:
    with pytest.raises(ValueError, match="max_chars"):
        ChunkSettings(target_chars=800, max_chars=400)
