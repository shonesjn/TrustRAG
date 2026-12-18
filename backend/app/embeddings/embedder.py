"""Text embedding wrapper using Sentence Transformers.

Text -> Tokens -> Transformer hidden states -> Mean pooling -> Dense vector.
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer


class Embedder:
    """Converts text strings into fixed-dimensional dense vector embeddings."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(
        self,
        texts: str | list[str],
        normalize: bool = True,
    ) -> np.ndarray:
        """Encode a single string or list of strings into a 2D NumPy array."""
        if isinstance(texts, str):
            texts = [texts]

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
        )
        return np.asarray(embeddings, dtype=np.float32)

    @property
    def dimension(self) -> int:
        """Return the embedding vector dimensionality."""
        if hasattr(self.model, "get_embedding_dimension"):
            return int(self.model.get_embedding_dimension())
        return int(self.model.get_sentence_embedding_dimension())
