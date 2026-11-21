"""FastAPI entry point for TrustRAG (Milestone 5 conventional RAG baseline)."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.documents import router as documents_router
from app.api.query import router as query_router
from app.config import settings


def create_app(retriever=None, generator=None) -> FastAPI:
    """Create and configure the FastAPI application.

    Optional `retriever` and `generator` arguments allow injecting lightweight
    fakes in tests without loading Hugging Face models.
    """
    app = FastAPI(
        title="TrustRAG API",
        description="Confidence-Aware Adaptive Retrieval-Augmented Generation (M5 baseline).",
        version="0.5.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.retriever = retriever
    app.state.generator = generator

    def get_retriever():
        if app.state.retriever is None:
            from app.embeddings.embedder import Embedder
            from app.retrieval import (
                BM25SearchIndex,
                CrossEncoderReranker,
                HybridRetriever,
                VectorSearchIndex,
            )

            embedder = Embedder(model_name=settings.embedding_model)
            reranker = CrossEncoderReranker(model_name=settings.reranker_model)
            app.state.retriever = HybridRetriever(
                vector_index=VectorSearchIndex(embedder=embedder),
                bm25_index=BM25SearchIndex(),
                reranker=reranker,
            )
        return app.state.retriever

    def get_generator():
        if app.state.generator is None:
            from app.generation import AnswerGenerator, create_llm_client

            llm_client = create_llm_client(settings)
            app.state.generator = AnswerGenerator(llm_client=llm_client)
        return app.state.generator

    app.state.get_retriever = get_retriever
    app.state.get_generator = get_generator

    @app.get("/health", tags=["system"])
    def health() -> dict[str, object]:
        indexed = (
            len(app.state.retriever.vector_index.chunks)
            if app.state.retriever is not None
            else 0
        )
        return {
            "status": "ok",
            "indexed_chunks": indexed,
            "llm_provider": settings.llm_provider,
            "llm_model": (
                settings.hf_llm_model
                if settings.llm_provider == "huggingface"
                else settings.ollama_model
            ),
        }

    app.include_router(documents_router)
    app.include_router(query_router)
    return app


app = create_app()
