"""Shared data structures for retrieval and reranking."""

from __future__ import annotations

from dataclasses import dataclass

from app.ingestion.chunker import Chunk


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved chunk paired with its retrieval/reranking score and source."""

    chunk: Chunk
    score: float
    retriever: str
    rank: int
