"""Cross-encoder reranking for retrieved candidate chunks."""

from __future__ import annotations

from sentence_transformers import CrossEncoder

from app.retrieval.models import RetrievedChunk


class CrossEncoderReranker:
    """Reranks candidate chunks by jointly scoring (query, chunk_text) pairs."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Score each candidate with the cross-encoder and return reordered results."""
        if not candidates:
            return []

        pairs = [(query, item.chunk.text) for item in candidates]
        scores = self.model.predict(pairs)

        rescored = sorted(
            zip(candidates, scores),
            key=lambda pair: float(pair[1]),
            reverse=True,
        )
        limit = len(rescored) if top_k is None else min(top_k, len(rescored))

        return [
            RetrievedChunk(
                chunk=item.chunk,
                score=float(score),
                retriever="hybrid_reranked",
                rank=rank,
            )
            for rank, (item, score) in enumerate(rescored[:limit], start=1)
        ]
