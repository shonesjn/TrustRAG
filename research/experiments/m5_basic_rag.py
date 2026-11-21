"""Milestone 5: Basic Conventional RAG Baseline Demo.

Pipeline:
    1. Ingest PDF into clean, traceable chunks.
    2. Retrieve candidate passages with HybridRetriever (FAISS + BM25 + RRF).
    3. Rerank top candidates with CrossEncoderReranker.
    4. Build a grounded prompt with numbered source tags.
    5. Generate an answer using Ollama or Hugging Face and display citations.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings
from app.embeddings.embedder import Embedder
from app.generation import (
    AnswerGenerator,
    LLMClientError,
    build_grounded_prompt,
    create_llm_client,
)
from app.ingestion import ingest_pdf
from app.retrieval import (
    BM25SearchIndex,
    CrossEncoderReranker,
    HybridRetriever,
    VectorSearchIndex,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="TrustRAG M5: Conventional RAG Baseline")
    parser.add_argument("--pdf", type=str, required=True, help="Path to PDF document.")
    parser.add_argument("--query", type=str, required=True, help="Question to answer.")
    parser.add_argument("--top-k", type=int, default=3, help="Passages sent to the LLM.")
    parser.add_argument(
        "--provider",
        choices=["ollama", "huggingface"],
        default="ollama",
        help="LLM backend (default: ollama).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override LLM model name (e.g. llama3.2 or google/flan-t5-base).",
    )
    parser.add_argument(
        "--show-prompt",
        action="store_true",
        help="Print the constructed grounded prompt sent to the LLM.",
    )
    args = parser.parse_args()

    cfg = Settings(
        llm_provider=args.provider,
        ollama_model=args.model if (args.provider == "ollama" and args.model) else Settings().ollama_model,
        hf_llm_model=args.model if (args.provider == "huggingface" and args.model) else Settings().hf_llm_model,
    )

    print(f"Ingesting {args.pdf}...")
    chunks = ingest_pdf(args.pdf, chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap)
    print(f"Created {len(chunks)} chunks. Building hybrid index & reranker...")

    retriever = HybridRetriever(
        vector_index=VectorSearchIndex(embedder=Embedder(cfg.embedding_model)),
        bm25_index=BM25SearchIndex(),
        reranker=CrossEncoderReranker(cfg.reranker_model),
    )
    retriever.add_chunks(chunks)

    retrieved = retriever.search_hybrid(args.query, top_k=args.top_k, use_reranker=True)
    if args.show_prompt:
        print("\n" + "=" * 72)
        print("Grounded Prompt:")
        print("-" * 72)
        print(build_grounded_prompt(args.query, retrieved))

    generator = AnswerGenerator(llm_client=create_llm_client(cfg))
    print("\n" + "=" * 72)
    print(f'Question: "{args.query}"')
    print("-" * 72)
    try:
        result = generator.generate(args.query, retrieved)
    except LLMClientError as exc:
        print(f"[LLM unavailable] {exc}")
        print("\nTop retrieved sources that would be sent to the LLM:")
        for idx, hit in enumerate(retrieved, start=1):
            print(
                f"  [Source {idx}] {hit.chunk.chunk_id} "
                f"(p.{hit.chunk.page_number}, score={hit.score:.4f}): "
                f"{hit.chunk.text[:140].replace(chr(10), ' ')}..."
            )
        return

    print(f"Answer ({result.model_name}):\n{result.answer}\n")
    print("Sources:")
    for src in result.sources:
        print(
            f"  [{src.source_id}] {src.document_name} (p.{src.page_number}, "
            f"id={src.chunk_id}, score={src.score:.4f})"
        )


if __name__ == "__main__":
    main()
