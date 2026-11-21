"""Document upload and indexing API routes."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from app.config import DOCUMENTS_DIR, settings
from app.ingestion import ingest_pdf

router = APIRouter(prefix="/api/documents", tags=["documents"])


@router.post("/upload")
async def upload_document(request: Request, file: UploadFile = File(...)) -> dict[str, object]:
    """Upload a PDF, extract & chunk it, and index chunks for hybrid retrieval."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename).name
    target_path = DOCUMENTS_DIR / safe_name

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    target_path.write_bytes(content)

    chunks = ingest_pdf(
        target_path,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        strategy="recursive",
    )
    if not chunks:
        raise HTTPException(status_code=422, detail="No extractable text found in PDF.")

    retriever = request.app.state.get_retriever()
    retriever.add_chunks(chunks)

    return {
        "document_name": safe_name,
        "chunks_added": len(chunks),
        "total_chunks": len(retriever.vector_index.chunks),
        "first_chunk_id": chunks[0].chunk_id,
    }


@router.get("")
def list_documents(request: Request) -> dict[str, object]:
    """Return indexed document names and their chunk counts."""
    retriever = request.app.state.get_retriever()
    counts = Counter(chunk.document_name for chunk in retriever.vector_index.chunks)
    return {
        "total_chunks": len(retriever.vector_index.chunks),
        "documents": [
            {"document_name": name, "chunk_count": count}
            for name, count in sorted(counts.items())
        ],
    }
