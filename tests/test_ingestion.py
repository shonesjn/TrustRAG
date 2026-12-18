"""Tests for Milestone 2: PDF ingestion, regex cleaning, and chunking."""

from __future__ import annotations

import sys
from pathlib import Path

import pymupdf
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ingestion import DocumentChunker, clean_text, ingest_pdf, load_pdf


def _create_sample_pdf(path: Path) -> Path:
    doc = pymupdf.open()
    pages = [
        (
            "Introduction\n\n"
            "Retrieval-augmented gen-\neration reduces hallucinations   in large language models.\n\n"
            "Abstract\n\n"
            "We propose TrustRAG, a confidence-aware adaptive framework that evaluates evidence "
            "sufficiency before generating an answer."
        ),
        (
            "Related Work\n\n"
            "Prior systems rely on dense vector retrieval and fixed top-k context windows. "
            "However, blind generation often fails when retrieved evidence is contradictory or sparse."
        ),
        (
            "Methodology\n\n"
            "Our pipeline combines hybrid search, cross-encoder reranking, NLI consistency checks, "
            "and a calibrated decision engine that chooses between Answer, Retrieve, and Abstain."
        ),
        (
            "Experimental Results\n\n"
            "Across benchmark datasets, selective abstention improves precision while maintaining "
            "high coverage on answerable questions."
        ),
    ]
    for content in pages:
        page = doc.new_page()
        page.insert_text((72, 72), content)
    doc.save(path)
    doc.close()
    return path


def test_clean_text_fixes_hyphenation_and_whitespace() -> None:
    raw = "This is a hyphen-\nated word   with  extra\tspaces.\r\n\r\n\r\nNext paragraph."
    cleaned = clean_text(raw)
    assert "hyphenated word with extra spaces." in cleaned
    assert "\r" not in cleaned
    assert "\n\n\n" not in cleaned
    assert cleaned.endswith("Next paragraph.")


def test_load_pdf_extracts_pages_with_metadata(tmp_path: Path) -> None:
    pdf_path = _create_sample_pdf(tmp_path / "sample_paper.pdf")
    pages = load_pdf(pdf_path)

    assert len(pages) == 4
    assert [p.page_number for p in pages] == [1, 2, 3, 4]
    assert all(p.document_name == "sample_paper.pdf" for p in pages)
    assert "Introduction" in pages[0].text
    assert "Methodology" in pages[2].text


def test_ingest_pdf_recursive_chunks_are_clean_and_traceable(tmp_path: Path) -> None:
    pdf_path = _create_sample_pdf(tmp_path / "research_paper.pdf")
    chunks = ingest_pdf(pdf_path, chunk_size=140, chunk_overlap=30, strategy="recursive")

    assert len(chunks) >= 4
    # Every chunk has a unique ID and valid traceability metadata
    chunk_ids = [c.chunk_id for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids))
    assert [c.chunk_index for c in chunks] == list(range(1, len(chunks) + 1))
    assert all(c.document_name == "research_paper.pdf" for c in chunks)
    assert all(1 <= c.page_number <= 4 for c in chunks)
    assert all(c.char_count == len(c.text) <= 140 for c in chunks)
    # Hyphenated word on page 1 ("gen-\neration") should be cleaned
    page_1_text = " ".join(c.text for c in chunks if c.page_number == 1)
    assert "generation" in page_1_text
    assert "gen-\neration" not in page_1_text


def test_fixed_chunking_with_overlap() -> None:
    chunker = DocumentChunker(chunk_size=20, chunk_overlap=5, strategy="fixed")
    pieces = chunker.chunk_text("abcdefghijklmnopqrstuvwxyz0123456789")
    assert len(pieces) >= 2
    assert all(len(p) <= 20 for p in pieces)
    # Overlap of 5 chars between first and second piece
    assert pieces[0][-5:] == pieces[1][:5]


def test_invalid_chunker_config_raises() -> None:
    with pytest.raises(ValueError):
        DocumentChunker(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        DocumentChunker(chunk_size=100, chunk_overlap=100)
