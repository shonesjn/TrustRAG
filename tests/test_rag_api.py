"""Tests for Milestone 5: Grounded generation, source attribution, and FastAPI RAG API."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pymupdf
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.generation import (
    AnswerGenerator,
    LLMClientError,
    build_context_block,
    build_grounded_prompt,
)
from app.ingestion.chunker import Chunk
from app.main import create_app
from app.retrieval import BM25SearchIndex, HybridRetriever, RetrievedChunk, VectorSearchIndex


class _FakeEmbedder:
    dimension = 3

    def encode(self, texts: str | list[str], normalize: bool = True) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        vocab = ("aset", "scheduling", "edge")
        rows = []
        for text in texts:
            lower = text.lower()
            vec = np.array([1.0 if w in lower else 0.0 for w in vocab], dtype=np.float32)
            if np.linalg.norm(vec) == 0:
                vec[0] = 0.01
            if normalize:
                vec = vec / np.linalg.norm(vec)
            rows.append(vec)
        return np.vstack(rows)


class _FakeLLM:
    def __init__(self, reply: str = "ASET is an adaptive RL-based edge scheduler [Source 1].") -> None:
        self.model_name = "mock-llm"
        self.reply = reply
        self.last_prompt: str | None = None

    def generate(self, prompt: str, temperature: float = 0.1, max_tokens: int = 512) -> str:
        self.last_prompt = prompt
        return self.reply


class _FailingLLM:
    model_name = "offline-ollama"

    def generate(self, prompt: str, temperature: float = 0.1, max_tokens: int = 512) -> str:
        raise LLMClientError("Ollama is not running.")


def _make_sample_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "ASET (Adaptive Scheduling of Edge Tasks) is a reinforcement learning based "
        "scheduler that dynamically assigns DNN inference workloads across the edge-cloud continuum.",
    )
    data = doc.tobytes()
    doc.close()
    return data


def test_prompt_and_answer_generator_attaches_sources() -> None:
    chunk = Chunk(
        chunk_id="paper_1_p001_c0001",
        text="ASET schedules inference jobs across edge and cloud nodes.",
        document_name="Paper 1.pdf",
        page_number=1,
        chunk_index=1,
        page_chunk_index=1,
        char_count=59,
        strategy="recursive",
    )
    retrieved = [RetrievedChunk(chunk=chunk, score=4.0296, retriever="hybrid_reranked", rank=1)]

    ctx = build_context_block(retrieved)
    assert "[Source 1]" in ctx
    assert "Paper 1.pdf" in ctx

    prompt = build_grounded_prompt("What is ASET?", retrieved)
    assert "ONLY the provided context" in prompt
    assert "Question: What is ASET?" in prompt

    llm = _FakeLLM()
    generator = AnswerGenerator(llm_client=llm)
    result = generator.generate("What is ASET?", retrieved)

    assert llm.last_prompt is not None
    assert "[Source 1]" in result.answer
    assert len(result.sources) == 1
    assert result.sources[0].chunk_id == "paper_1_p001_c0001"
    assert result.sources[0].page_number == 1


def test_fastapi_upload_list_and_query_flow() -> None:
    retriever = HybridRetriever(
        vector_index=VectorSearchIndex(embedder=_FakeEmbedder()),  # type: ignore[arg-type]
        bm25_index=BM25SearchIndex(),
        reranker=None,
    )
    generator = AnswerGenerator(llm_client=_FakeLLM())
    client = TestClient(create_app(retriever=retriever, generator=generator))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # Querying before upload should fail clearly with 400
    empty_query = client.post("/api/query", json={"question": "What is ASET?"})
    assert empty_query.status_code == 400

    # Upload a PDF
    pdf_bytes = _make_sample_pdf_bytes()
    upload = client.post(
        "/api/documents/upload",
        files={"file": ("test_paper.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload.status_code == 200
    assert upload.json()["document_name"] == "test_paper.pdf"
    assert upload.json()["chunks_added"] >= 1

    # List documents
    docs = client.get("/api/documents")
    assert docs.status_code == 200
    assert docs.json()["documents"][0]["document_name"] == "test_paper.pdf"

    # Query with citations (M5 conventional RAG baseline)
    ans = client.post(
        "/api/query",
        json={"question": "What is ASET?", "top_k": 1, "use_reranker": False, "adaptive": False},
    )
    assert ans.status_code == 200
    body = ans.json()
    assert "ASET" in body["answer"]
    assert body["model_name"] == "mock-llm"
    assert len(body["sources"]) == 1
    assert body["sources"][0]["source_id"] == "Source 1"
    assert body["sources"][0]["document_name"] == "test_paper.pdf"


def test_fastapi_returns_503_when_llm_unavailable() -> None:
    retriever = HybridRetriever(
        vector_index=VectorSearchIndex(embedder=_FakeEmbedder()),  # type: ignore[arg-type]
        bm25_index=BM25SearchIndex(),
    )
    generator = AnswerGenerator(llm_client=_FailingLLM())
    client = TestClient(create_app(retriever=retriever, generator=generator))

    client.post(
        "/api/documents/upload",
        files={"file": ("offline.pdf", _make_sample_pdf_bytes(), "application/pdf")},
    )
    resp = client.post("/api/query", json={"question": "What is ASET?", "use_reranker": False})
    assert resp.status_code == 503
    assert "Ollama is not running" in resp.json()["detail"]
