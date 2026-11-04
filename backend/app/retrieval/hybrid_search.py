"""Hybrid retrieval combining dense FAISS, sparse BM25, RRF, and reranking."""

from __future__ import annotations

from app.ingestion.chunker import Chunk
from app.retrieval.bm25_search import BM25SearchIndex
from app.retrieval.models import RetrievedChunk
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.vector_search import VectorSearchIndex


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    rrf_k: int = 60,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked lists using Reciprocal Rank Fusion (RRF).

    Score(d) = sum_{r in lists} 1 / (rrf_k + rank_r(d))
    """
    fused_scores: dict[str, float] = {}
    chunk_by_id: dict[str, Chunk] = {}

    for results in ranked_lists:
        for rank_idx, item in enumerate(results, start=1):
            cid = item.chunk.chunk_id
            chunk_by_id[cid] = item.chunk
            fused_scores[cid] = fused_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank_idx)

    ordered = sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True)
    limit = len(ordered) if top_k is None else min(top_k, len(ordered))

    return [
        RetrievedChunk(
            chunk=chunk_by_id[cid],
            score=float(score),
            retriever="hybrid_rrf",
            rank=rank,
        )
        for rank, (cid, score) in enumerate(ordered[:limit], start=1)
    ]


class HybridRetriever:
    """Orchestrates dense (FAISS), sparse (BM25), RRF fusion, and reranking."""

    def __init__(
        self,
        vector_index: VectorSearchIndex | None = None,
        bm25_index: BM25SearchIndex | None = None,
        reranker: CrossEncoderReranker | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.vector_index = vector_index or VectorSearchIndex()
        self.bm25_index = bm25_index or BM25SearchIndex()
        self.reranker = reranker
        self.rrf_k = rrf_k

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """Index chunks into both dense vector and sparse BM25 stores."""
        self.vector_index.add_chunks(chunks)
        self.bm25_index.add_chunks(chunks)

    def search_dense(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Run dense FAISS vector search only."""
        return self.vector_index.search(query, top_k=top_k)

    def search_sparse(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Run sparse BM25 keyword search only."""
        return self.bm25_index.search(query, top_k=top_k)

    def search_hybrid(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 10,
        use_reranker: bool = True,
    ) -> list[RetrievedChunk]:
        """Run BM25 + FAISS, fuse via RRF, and optionally rerank with cross-encoder."""
        pool_k = max(top_k, candidate_k)
        dense_hits = self.search_dense(query, top_k=pool_k)
        sparse_hits = self.search_sparse(query, top_k=pool_k)

        fused = reciprocal_rank_fusion(
            [dense_hits, sparse_hits],
            rrf_k=self.rrf_k,
            top_k=pool_k if (use_reranker and self.reranker is not None) else top_k,
        )

        if use_reranker and self.reranker is not None:
            return self.reranker.rerank(query, fused, top_k=top_k)
        return fused[:top_k]
