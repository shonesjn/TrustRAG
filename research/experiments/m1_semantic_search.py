"""Milestone 1: Embedding-Based Semantic Search Demo.

Demonstrates how text becomes dense vectors and how cosine similarity
ranks sentences by semantic relevance to a user question.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Allow importing from backend/app when running from the repo root.
BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.embeddings.embedder import Embedder

DEFAULT_SENTENCES = [
    "Transformers use self-attention to weigh the importance of each token in a sequence.",
    "Cosine similarity measures the angle between two embedding vectors regardless of length.",
    "Retrieval-Augmented Generation combines document search with large language models.",
    "Photosynthesis is the process by which green plants convert sunlight into chemical energy.",
    "Python is a popular programming language for data science and machine learning.",
]


def rank_sentences(
    sentences: list[str],
    query: str,
    embedder: Embedder,
) -> tuple[list[tuple[int, str, float]], np.ndarray, np.ndarray]:
    """Encode sentences and query, then rank sentences by cosine similarity."""
    sentence_embeddings = embedder.encode(sentences, normalize=True)
    query_embedding = embedder.encode(query, normalize=True)

    # Shape: (1, len(sentences)) -> flatten to (len(sentences),)
    scores = cosine_similarity(query_embedding, sentence_embeddings)[0]

    ranked = sorted(
        [(idx, sent, float(score)) for idx, (sent, score) in enumerate(zip(sentences, scores), start=1)],
        key=lambda item: item[2],
        reverse=True,
    )
    return ranked, sentence_embeddings, query_embedding


def main() -> None:
    parser = argparse.ArgumentParser(description="TrustRAG M1: Semantic Search over 5 sentences")
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Question to search against the 5 sentences (prompts interactively if omitted).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all-MiniLM-L6-v2",
        help="SentenceTransformer model name (default: all-MiniLM-L6-v2).",
    )
    args = parser.parse_args()

    print(f"Loading embedding model '{args.model}'...")
    embedder = Embedder(model_name=args.model)
    print(f"Model ready. Embedding dimension: {embedder.dimension}\n")

    print("Corpus (5 sentences):")
    for i, sentence in enumerate(DEFAULT_SENTENCES, start=1):
        print(f"  [{i}] {sentence}")
    print()

    query = args.query
    if not query:
        try:
            query = input("Enter your question: ").strip()
        except EOFError:
            query = ""
        if not query:
            query = "How do language models know which words are important?"
            print(f"Using default question: {query}")

    ranked, sent_vecs, query_vec = rank_sentences(DEFAULT_SENTENCES, query, embedder)

    print(f"\nQuery vector shape: {query_vec.shape} | Corpus matrix shape: {sent_vecs.shape}")
    print(f"First 5 dimensions of query vector: {np.round(query_vec[0, :5], 4)}\n")

    print(f"Ranked results for: \"{query}\"")
    print("-" * 72)
    for rank, (orig_idx, sentence, score) in enumerate(ranked, start=1):
        print(f"Rank {rank} | Score: {score:.4f} | [Sentence {orig_idx}] {sentence}")


if __name__ == "__main__":
    main()
