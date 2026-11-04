"""Dense vector retrieval using FAISS and normalized embeddings."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from app.embeddings.embedder import Embedder
from app.ingestion.chunker import Chunk
from app.retrieval.models import RetrievedChunk


class VectorSearchIndex:
    """FAISS-backed dense semantic search index over Chunk objects."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder = embedder or Embedder()
        self.dimension = self.embedder.dimension
        # Inner product on L2-normalized vectors equals cosine similarity.
        self.index = faiss.IndexFlatIP(self.dimension)
        self.chunks: list[Chunk] = []

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """Embed and index a list of chunks."""
        if not chunks:
            return
        texts = [c.text for c in chunks]
        embeddings = self.embedder.encode(texts, normalize=True)
        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Return the top-k semantically similar chunks for a query."""
        if not self.chunks or top_k <= 0:
            return []

        k = min(top_k, len(self.chunks))
        query_vec = np.ascontiguousarray(
            self.embedder.encode(query, normalize=True), dtype=np.float32
        )
        scores, indices = self.index.search(query_vec, k)

        results: list[RetrievedChunk] = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
            if idx < 0:
                continue
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[int(idx)],
                    score=float(score),
                    retriever="dense_faiss",
                    rank=rank,
                )
            )
        return results

    def save(self, directory: str | Path) -> None:
        """Persist the FAISS index and chunk metadata to disk."""
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(target / "index.faiss"))
        payload = [chunk.to_dict() for chunk in self.chunks]
        (target / "chunks.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(
        cls,
        directory: str | Path,
        embedder: Embedder | None = None,
    ) -> VectorSearchIndex:
        """Load a persisted FAISS index and chunk metadata from disk."""
        source = Path(directory)
        instance = cls(embedder=embedder)
        instance.index = faiss.read_index(str(source / "index.faiss"))
        raw_chunks = json.loads((source / "chunks.json").read_text(encoding="utf-8"))
        instance.chunks = [Chunk(**item) for item in raw_chunks]
        return instance
