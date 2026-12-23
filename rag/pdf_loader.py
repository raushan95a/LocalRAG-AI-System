"""Read a PDF and split it into overlapping, page-tagged text chunks."""

import re
from dataclasses import dataclass

import pypdf


@dataclass
class Chunk:
    text: str
    page: int    # 1-based page number where the chunk starts
    source: str  # file name


def _clean(text: str) -> str:
    text = text.replace("\u00ad", "")              # soft hyphens
    text = re.sub(r"-\n(\w)", r"\1", text)         # re-join hyphenated line breaks
    text = re.sub(r"\s+", " ", text)               # collapse all whitespace
    return text.strip()


def read_pages(path: str) -> list[str]:
    """Return the cleaned text of every page (empty string for image-only pages)."""
    reader = pypdf.PdfReader(path)
    return [_clean(page.extract_text() or "") for page in reader.pages]


def split_into_chunks(pages: list[str], source: str, size: int, overlap: int) -> list[Chunk]:
    """
    Sliding-window chunking over words.

    Works on any PDF layout (unlike blank-line paragraph splitting) and keeps
    every chunk well under the embedder's token limit. Each chunk remembers
    the page it starts on so answers can cite their source.
    """
    if overlap >= size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    words: list[str] = []
    word_pages: list[int] = []
    for page_no, text in enumerate(pages, start=1):
        page_words = text.split()
        words.extend(page_words)
        word_pages.extend([page_no] * len(page_words))

    chunks: list[Chunk] = []
    step = size - overlap
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        chunks.append(Chunk(" ".join(piece), word_pages[start], source))
        if start + size >= len(words):
            break
    return chunks


def load_pdf(path: str, source: str, size: int, overlap: int) -> list[Chunk]:
    return split_into_chunks(read_pages(path), source, size, overlap)
