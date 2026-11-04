"""Sparse keyword retrieval using BM25."""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from app.ingestion.chunker import Chunk
from app.retrieval.models import RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25."""
    return _TOKEN_RE.findall(text.lower())


class BM25SearchIndex:
    """BM25Okapi sparse keyword search index over Chunk objects."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """Add chunks and rebuild the BM25 index."""
        if not chunks:
            return
        self.chunks.extend(chunks)
        self._tokenized_corpus.extend(tokenize(c.text) for c in chunks)
        self._bm25 = BM25Okapi(self._tokenized_corpus)

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Return the top-k chunks ranked by BM25 keyword score."""
        if not self.chunks or self._bm25 is None or top_k <= 0:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(self.chunks)),
            key=lambda i: float(scores[i]),
            reverse=True,
        )[: min(top_k, len(self.chunks))]

        return [
            RetrievedChunk(
                chunk=self.chunks[idx],
                score=float(scores[idx]),
                retriever="sparse_bm25",
                rank=rank,
            )
            for rank, idx in enumerate(ranked_indices, start=1)
        ]
