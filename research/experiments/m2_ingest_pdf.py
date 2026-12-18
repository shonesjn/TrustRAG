"""Milestone 2: PDF Ingestion & Chunking Demo.

Extracts text from a PDF, cleans formatting with regex, and splits it into
traceable chunks with page numbers, document names, and unique chunk IDs.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import pymupdf

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ingestion import ingest_pdf


def create_demo_pdf(target_path: Path) -> Path:
    """Create a 4-page sample research paper PDF for testing."""
    doc = pymupdf.open()
    sample_pages = [
        (
            "Introduction\n\n"
            "Large language models often hallucinate when answering questions without verified "
            "external evidence. Retrieval-Augmented Generation (RAG) mitigates this by grounding "
            "responses in retrieved docu-\nment passages.\n\n"
            "Abstract\n\n"
            "TrustRAG extends conventional RAG with evidence sufficiency analysis, NLI-based "
            "consistency checks, and calibrated confidence estimation to decide whether to "
            "Answer, Retrieve again, or Abstain."
        ),
        (
            "Related Work\n\n"
            "Standard RAG pipelines retrieve top-k chunks using dense embeddings or BM25 and "
            "immediately pass them to a generator. Selective prediction and conformal risk "
            "control inspire our abstention mechanism."
        ),
        (
            "Methodology\n\n"
            "Documents are ingested page-by-page, cleaned using regular expressions, and split "
            "into overlapping chunks. Each chunk retains its document name, page number, and "
            "unique identifier for end-to-end citation traceability."
        ),
        (
            "Experimental Results\n\n"
            "Our experiments evaluate answer accuracy, abstention precision, and risk-coverage "
            "trade-offs across multi-hop and unanswerable question answering benchmarks."
        ),
    ]
    for page_text in sample_pages:
        page = doc.new_page()
        page.insert_text((72, 72), page_text)
    doc.save(target_path)
    doc.close()
    return target_path


def main() -> None:
    parser = argparse.ArgumentParser(description="TrustRAG M2: PDF Ingestion & Chunking")
    parser.add_argument(
        "--pdf",
        type=str,
        default=None,
        help="Path to a PDF file. If omitted, generates a 4-page sample research paper.",
    )
    parser.add_argument("--chunk-size", type=int, default=260, help="Max characters per chunk.")
    parser.add_argument("--overlap", type=int, default=40, help="Character overlap between chunks.")
    parser.add_argument(
        "--strategy",
        choices=["recursive", "fixed"],
        default="recursive",
        help="Chunking strategy (default: recursive).",
    )
    args = parser.parse_args()

    if args.pdf:
        pdf_path = Path(args.pdf)
        chunks = ingest_pdf(
            pdf_path,
            chunk_size=args.chunk_size,
            chunk_overlap=args.overlap,
            strategy=args.strategy,
        )
    else:
        with tempfile.TemporaryDirectory() as tmp_dir:
            demo_pdf = create_demo_pdf(Path(tmp_dir) / "sample_research_paper.pdf")
            chunks = ingest_pdf(
                demo_pdf,
                chunk_size=args.chunk_size,
                chunk_overlap=args.overlap,
                strategy=args.strategy,
            )

    print(f"Produced {len(chunks)} clean, traceable chunks ({args.strategy} strategy):\n")
    for chunk in chunks:
        preview = chunk.text.replace("\n", " ")
        if len(preview) > 95:
            preview = preview[:92] + "..."
        print(
            f"Chunk {chunk.chunk_index:03d} | ID: {chunk.chunk_id} | "
            f"Doc: {chunk.document_name} | Page {chunk.page_number} | "
            f"Chars: {chunk.char_count}\n  -> {preview}\n"
        )


if __name__ == "__main__":
    main()
