"""Tests for Milestone 4: FAISS, BM25, RRF hybrid retrieval, and evaluation metrics."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.evaluation import QueryEvaluationCase, evaluate_retrieval, mrr, ndcg_at_k, recall_at_k
from app.ingestion.chunker import Chunk
from app.retrieval import (
    BM25SearchIndex,
    HybridRetriever,
    RetrievedChunk,
    VectorSearchIndex,
    reciprocal_rank_fusion,
)


class _DeterministicEmbedder:
    """Lightweight bag-of-keywords embedder for fast, offline FAISS unit tests."""

    dimension = 4

    def encode(self, texts: str | list[str], normalize: bool = True) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        vocab = ("irrigation", "drip", "solar", "transformer")
        rows = []
        for text in texts:
            lower = text.lower()
            vec = np.array([1.0 if word in lower else 0.0 for word in vocab], dtype=np.float32)
            if np.linalg.norm(vec) == 0:
                vec[0] = 0.01
            if normalize:
                vec = vec / np.linalg.norm(vec)
            rows.append(vec)
        return np.vstack(rows)


class _MockReranker:
    """Deterministic reranker that boosts chunks containing exact target terms."""

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        query_terms = set(query.lower().split())
        rescored = sorted(
            candidates,
            key=lambda item: sum(1 for t in query_terms if t in item.chunk.text.lower()),
            reverse=True,
        )
        limit = len(rescored) if top_k is None else min(top_k, len(rescored))
        return [
            RetrievedChunk(
                chunk=item.chunk,
                score=float(len(rescored) - idx),
                retriever="hybrid_reranked",
                rank=idx + 1,
            )
            for idx, item in enumerate(rescored[:limit])
        ]


def _make_chunks() -> list[Chunk]:
    texts = [
        "The proposed irrigation mechanism uses soil-moisture sensors and automated drip valves.",
        "Solar panels supply renewable power to the field controller unit.",
        "Transformers rely on self-attention to model long-range token dependencies.",
        "Manual flood watering wastes up to 40 percent of agricultural freshwater.",
    ]
    return [
        Chunk(
            chunk_id=f"doc_p001_c{i:04d}",
            text=text,
            document_name="agri_paper.pdf",
            page_number=1,
            chunk_index=i,
            page_chunk_index=i,
            char_count=len(text),
            strategy="recursive",
        )
        for i, text in enumerate(texts, start=1)
    ]


def test_bm25_and_faiss_search_and_persistence(tmp_path: Path) -> None:
    chunks = _make_chunks()
    bm25 = BM25SearchIndex()
    bm25.add_chunks(chunks)
    bm25_hits = bm25.search("proposed irrigation mechanism", top_k=2)
    assert bm25_hits[0].chunk.chunk_id == "doc_p001_c0001"
    assert bm25_hits[0].retriever == "sparse_bm25"

    embedder = _DeterministicEmbedder()
    vec_index = VectorSearchIndex(embedder=embedder)  # type: ignore[arg-type]
    vec_index.add_chunks(chunks)
    vec_hits = vec_index.search("irrigation drip", top_k=2)
    assert vec_hits[0].chunk.chunk_id == "doc_p001_c0001"
    assert vec_hits[0].retriever == "dense_faiss"

    # Verify FAISS save & load round-trip
    vec_index.save(tmp_path / "faiss_store")
    reloaded = VectorSearchIndex.load(tmp_path / "faiss_store", embedder=embedder)  # type: ignore[arg-type]
    reloaded_hits = reloaded.search("irrigation drip", top_k=1)
    assert reloaded_hits[0].chunk.chunk_id == "doc_p001_c0001"


def test_reciprocal_rank_fusion_combines_ranks() -> None:
    chunks = _make_chunks()
    dense = [
        RetrievedChunk(chunk=chunks[1], score=0.9, retriever="dense_faiss", rank=1),
        RetrievedChunk(chunk=chunks[0], score=0.8, retriever="dense_faiss", rank=2),
    ]
    sparse = [
        RetrievedChunk(chunk=chunks[0], score=5.0, retriever="sparse_bm25", rank=1),
        RetrievedChunk(chunk=chunks[2], score=3.0, retriever="sparse_bm25", rank=2),
    ]
    fused = reciprocal_rank_fusion([dense, sparse], rrf_k=60, top_k=3)
    # chunks[0] appears in both lists (rank 2 + rank 1) so it must win RRF
    assert fused[0].chunk.chunk_id == "doc_p001_c0001"
    expected_score = (1.0 / 62) + (1.0 / 61)
    assert fused[0].score == pytest.approx(expected_score)


def test_hybrid_retriever_with_reranker() -> None:
    chunks = _make_chunks()
    retriever = HybridRetriever(
        vector_index=VectorSearchIndex(embedder=_DeterministicEmbedder()),  # type: ignore[arg-type]
        bm25_index=BM25SearchIndex(),
        reranker=_MockReranker(),  # type: ignore[arg-type]
    )
    retriever.add_chunks(chunks)
    hits = retriever.search_hybrid("What is the proposed irrigation mechanism?", top_k=2)
    assert len(hits) == 2
    assert hits[0].chunk.chunk_id == "doc_p001_c0001"
    assert hits[0].retriever == "hybrid_reranked"


def test_retrieval_metrics_and_evaluate_retrieval() -> None:
    retrieved = ["c2", "c1", "c3"]
    relevant = {"c1", "c4"}

    assert recall_at_k(retrieved, relevant, k=2) == pytest.approx(0.5)
    assert mrr(retrieved, relevant) == pytest.approx(0.5)
    # c1 is at rank 2: DCG = 1 / log2(3), IDCG for 2 relevant items at k=3 = 1/log2(2) + 1/log2(3)
    expected_ndcg = (1.0 / math.log2(3)) / (1.0 + 1.0 / math.log2(3))
    assert ndcg_at_k(retrieved, relevant, k=3) == pytest.approx(expected_ndcg)

    chunks = _make_chunks()
    retriever = HybridRetriever(
        vector_index=VectorSearchIndex(embedder=_DeterministicEmbedder()),  # type: ignore[arg-type]
        bm25_index=BM25SearchIndex(),
    )
    retriever.add_chunks(chunks)
    cases = [
        QueryEvaluationCase(
            query="proposed irrigation mechanism",
            relevant_ids={"doc_p001_c0001"},
        )
    ]
    summary = evaluate_retrieval(cases, retriever.search_sparse, k=2)
    assert summary["recall@2"] == pytest.approx(1.0)
    assert summary["mrr"] == pytest.approx(1.0)
    assert summary["ndcg@2"] == pytest.approx(1.0)
