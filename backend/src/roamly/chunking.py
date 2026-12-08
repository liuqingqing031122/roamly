"""Split the readable text of an official page into evidence chunks (Phase 1).

The page text comes from `web_fetch.extract_text`: one block (paragraph, heading,
table cell, list item) per line, without markup. Chunking works on that text only, so
it also applies to stored snapshots.

1. Lines are grouped into sections. A heading-like line (short, no sentence
   punctuation, no times, prices, or day names) starts a new section once the current
   section has content; runs of headings stay together with the content that follows
   them. A "data" line (with a digit, a currency sign, or a weekday or month name)
   never starts a section, so a schedule or price list stays with its heading.
2. Consecutive sections are packed into chunks of about `target_chars`. A section is
   only split when it is longer than `max_chars`, and then on line boundaries.

Every chunk is a contiguous span of the page text (`text == page.text[char_start:
char_end]`), so an excerpt found in a chunk is also found in the page, and every chunk
records its page URL and title. Chunk ids are derived from the URL, the position, and
the text, so the same page text always gives the same ids.
"""

import hashlib
import re
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, model_validator

from roamly.text_terms import DATE_WORDS, fold

_DATA_CHARS = re.compile(r"[0-9€$£]")
_WORD = re.compile(r"[a-z]+")
_SENTENCE_END = (".", "!", "?", ";", ",")


class ChunkSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    target_chars: int = Field(default=600, ge=100)
    max_chars: int = Field(default=1200, ge=100)
    heading_max_chars: int = Field(default=60, ge=10)

    @model_validator(mode="after")
    def check_sizes(self) -> "ChunkSettings":
        if self.max_chars < self.target_chars:
            raise ValueError("max_chars must not be smaller than target_chars")
        return self


class Chunk(BaseModel):
    """A contiguous passage of one official page, with its provenance."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    place_name: str
    source_url: str  # the page's final URL
    page_title: str | None
    # The heading-like line the chunk's first section starts with, if any.
    heading: str | None
    text: str
    char_start: int
    char_end: int


@dataclass(frozen=True)
class _Line:
    start: int
    end: int
    text: str


def is_data_line(line: str) -> bool:
    """Times, prices, dates, or day names: lines that belong to the section above."""
    if _DATA_CHARS.search(line):
        return True
    return any(word in DATE_WORDS for word in _WORD.findall(fold(line)))


def is_heading_line(line: str, max_chars: int = 60) -> bool:
    stripped = line.strip()
    return (
        0 < len(stripped) <= max_chars
        and not stripped.endswith(_SENTENCE_END)
        and any(char.isalpha() for char in stripped)
        and not is_data_line(stripped)
    )


def chunk_spans(
    text: str, settings: ChunkSettings | None = None
) -> list[tuple[int, int, str | None]]:
    """(char_start, char_end, heading) of each chunk of `text`, in order."""
    settings = settings or ChunkSettings()
    lines = _lines(text)
    sections = _sections(lines, settings)
    spans: list[tuple[int, int, str | None]] = []
    current: list[_Line] = []
    heading: str | None = None

    def flush() -> None:
        nonlocal current, heading
        if current:
            spans.append((current[0].start, current[-1].end, heading))
        current, heading = [], None

    for section_heading, section in sections:
        size = section[-1].end - section[0].start
        if size > settings.max_chars:
            flush()
            for piece in _split_section(section, settings.max_chars):
                spans.append((piece[0].start, piece[-1].end, section_heading))
            continue
        if current and section[-1].end - current[0].start > settings.target_chars:
            flush()
        if not current:
            heading = section_heading
        current += section
    flush()
    return spans


def chunk_page(
    *,
    text: str,
    source_url: str,
    page_title: str | None,
    place_name: str,
    settings: ChunkSettings | None = None,
) -> list[Chunk]:
    """The chunks of one page's readable text."""
    chunks = []
    for start, end, heading in chunk_spans(text, settings):
        passage = text[start:end]
        key = f"{source_url}\n{start}\n{passage}".encode()
        chunks.append(
            Chunk(
                chunk_id=f"ck-{hashlib.sha256(key).hexdigest()[:12]}",
                place_name=place_name,
                source_url=source_url,
                page_title=page_title,
                heading=heading,
                text=passage,
                char_start=start,
                char_end=end,
            )
        )
    return chunks


def _lines(text: str) -> list[_Line]:
    lines, position = [], 0
    for raw in text.split("\n"):
        if raw.strip():
            lines.append(_Line(position, position + len(raw), raw))
        position += len(raw) + 1
    return lines


def _sections(lines: list[_Line], settings: ChunkSettings) -> list[tuple[str | None, list[_Line]]]:
    sections: list[tuple[str | None, list[_Line]]] = []
    current: list[_Line] = []
    has_content = False
    for line in lines:
        heading = is_heading_line(line.text, settings.heading_max_chars)
        if heading and has_content:
            sections.append(_section(current, settings))
            current, has_content = [], False
        current.append(line)
        has_content = has_content or not heading
    if current:
        sections.append(_section(current, settings))
    return sections


def _section(lines: list[_Line], settings: ChunkSettings) -> tuple[str | None, list[_Line]]:
    first = lines[0].text
    return (first if is_heading_line(first, settings.heading_max_chars) else None), lines


def _split_section(lines: list[_Line], max_chars: int) -> list[list[_Line]]:
    """Pack whole lines into pieces of at most `max_chars`; split a longer line by
    characters (every piece is still a contiguous span of the page text)."""
    units: list[_Line] = []
    for line in lines:
        for offset in range(0, len(line.text), max_chars):
            piece = line.text[offset : offset + max_chars]
            units.append(_Line(line.start + offset, line.start + offset + len(piece), piece))
    pieces: list[list[_Line]] = []
    for unit in units:
        if pieces and unit.end - pieces[-1][0].start <= max_chars:
            pieces[-1].append(unit)
        else:
            pieces.append([unit])
    return pieces
