"""PDF text extraction using PyMuPDF."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass(frozen=True)
class PageContent:
    """Extracted raw text and source metadata for a single PDF page."""

    document_name: str
    page_number: int
    text: str
    source_path: str


def load_pdf(pdf_path: str | Path) -> list[PageContent]:
    """Extract text page-by-page from a PDF file.

    Args:
        pdf_path: Path to the input PDF file.

    Returns:
        A list of PageContent objects ordered by 1-based page number.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path.name}")

    pages: list[PageContent] = []
    with pymupdf.open(path) as doc:
        for page_idx, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            pages.append(
                PageContent(
                    document_name=path.name,
                    page_number=page_idx,
                    text=text,
                    source_path=str(path.resolve()),
                )
            )
    return pages
