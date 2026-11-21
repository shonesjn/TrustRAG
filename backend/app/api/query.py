"""Question-answering API route (Milestone 5 conventional RAG baseline)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.config import settings
from app.generation import LLMClientError

router = APIRouter(prefix="/api", tags=["query"])


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question to answer.")
    top_k: int = Field(default=settings.default_top_k, ge=1, le=20)
    candidate_k: int = Field(default=settings.default_candidate_k, ge=1, le=50)
    use_reranker: bool = Field(default=True)


@router.post("/query")
def query_documents(request: Request, body: QueryRequest) -> dict[str, object]:
    """Retrieve relevant passages, rerank, and generate a cited answer."""
    retriever = request.app.state.get_retriever()
    if not retriever.vector_index.chunks:
        raise HTTPException(
            status_code=400,
            detail="No documents indexed yet. Upload a PDF via POST /api/documents/upload first.",
        )

    retrieved = retriever.search_hybrid(
        body.question,
        top_k=body.top_k,
        candidate_k=body.candidate_k,
        use_reranker=body.use_reranker,
    )

    generator = request.app.state.get_generator()
    try:
        rag_answer = generator.generate(body.question, retrieved)
    except LLMClientError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return rag_answer.to_dict()
