"""Fixed-size and recursive document chunking with overlap and traceability metadata."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from app.ingestion.pdf_loader import PageContent, load_pdf
from app.ingestion.text_cleaner import clean_text

ChunkStrategy = Literal["recursive", "fixed"]
DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")


@dataclass(frozen=True)
class Chunk:
    """A clean, traceable text chunk produced from a document page."""

    chunk_id: str
    text: str
    document_name: str
    page_number: int
    chunk_index: int
    page_chunk_index: int
    char_count: int
    strategy: ChunkStrategy

    def to_dict(self) -> dict[str, object]:
        """Serialize chunk and metadata to a plain dictionary."""
        return asdict(self)


def _slugify_doc_name(document_name: str) -> str:
    stem = Path(document_name).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    return slug or "document"


def _fixed_split(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into fixed-size character windows with overlap."""
    if not text:
        return []
    step = chunk_size - chunk_overlap
    chunks: list[str] = []
    start = 0
    while start < len(text):
        piece = text[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(text):
            break
        start += step
    return chunks


def _recursive_split(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: tuple[str, ...] = DEFAULT_SEPARATORS,
) -> list[str]:
    """Recursively split text along structural boundaries, then merge with overlap."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    # Pick the coarsest separator present in the text; fall back to fixed split.
    separator = ""
    remaining_separators: tuple[str, ...] = ()
    for idx, sep in enumerate(separators):
        if sep == "":
            separator = ""
            remaining_separators = ()
            break
        if sep in text:
            separator = sep
            remaining_separators = separators[idx + 1 :]
            break

    if separator == "":
        return _fixed_split(text, chunk_size, chunk_overlap)

    raw_parts = text.split(separator)
    atomic_parts: list[str] = []
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        if len(part) <= chunk_size:
            atomic_parts.append(part)
        else:
            atomic_parts.extend(
                _recursive_split(part, chunk_size, chunk_overlap, remaining_separators)
            )

    # Merge atomic parts into chunks up to chunk_size, carrying trailing overlap.
    chunks: list[str] = []
    current = ""
    joiner = separator if separator != "\n\n" else "\n\n"

    for part in atomic_parts:
        candidate = f"{current}{joiner}{part}" if current else part
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
            if chunk_overlap > 0:
                overlap_tail = current[-chunk_overlap:].lstrip()
                candidate_with_overlap = (
                    f"{overlap_tail}{joiner}{part}" if overlap_tail else part
                )
                current = (
                    candidate_with_overlap
                    if len(candidate_with_overlap) <= chunk_size
                    else part
                )
            else:
                current = part
        else:
            current = part

    if current:
        chunks.append(current)

    return chunks


class DocumentChunker:
    """Splits cleaned document pages into overlapping, traceable Chunk objects."""

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
        strategy: ChunkStrategy = "recursive",
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size.")
        if strategy not in ("recursive", "fixed"):
            raise ValueError(f"Unsupported chunking strategy: {strategy}")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = strategy

    def chunk_text(self, text: str) -> list[str]:
        """Split a single string according to the configured strategy."""
        if self.strategy == "fixed":
            return _fixed_split(text, self.chunk_size, self.chunk_overlap)
        return _recursive_split(text, self.chunk_size, self.chunk_overlap)

    def chunk_pages(
        self,
        pages: list[PageContent],
        clean: bool = True,
    ) -> list[Chunk]:
        """Convert extracted pages into uniquely identified, metadata-rich chunks."""
        chunks: list[Chunk] = []
        global_idx = 0

        for page in pages:
            page_text = clean_text(page.text) if clean else page.text.strip()
            if not page_text:
                continue

            doc_slug = _slugify_doc_name(page.document_name)
            raw_chunks = self.chunk_text(page_text)
            for page_chunk_idx, chunk_text in enumerate(raw_chunks, start=1):
                global_idx += 1
                chunk_id = f"{doc_slug}_p{page.page_number:03d}_c{global_idx:04d}"
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        text=chunk_text,
                        document_name=page.document_name,
                        page_number=page.page_number,
                        chunk_index=global_idx,
                        page_chunk_index=page_chunk_idx,
                        char_count=len(chunk_text),
                        strategy=self.strategy,
                    )
                )

        return chunks


def ingest_pdf(
    pdf_path: str | Path,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    strategy: ChunkStrategy = "recursive",
) -> list[Chunk]:
    """Load a PDF, clean its text, and return traceable chunks."""
    pages = load_pdf(pdf_path)
    chunker = DocumentChunker(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        strategy=strategy,
    )
    return chunker.chunk_pages(pages, clean=True)
