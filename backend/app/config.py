"""Central configuration for the TrustRAG backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
STORAGE_DIR = ROOT_DIR / "storage"
DOCUMENTS_DIR = STORAGE_DIR / "documents"
VECTOR_INDEX_DIR = STORAGE_DIR / "vector_index"


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables with safe defaults."""

    # Models
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    reranker_model: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

    # LLM backend ("ollama" or "huggingface")
    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama").lower()
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2")
    ollama_timeout: float = float(os.getenv("OLLAMA_TIMEOUT", "120"))
    hf_llm_model: str = os.getenv("HF_LLM_MODEL", "google/flan-t5-base")

    # Ingestion & retrieval defaults
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    default_top_k: int = int(os.getenv("DEFAULT_TOP_K", "3"))
    default_candidate_k: int = int(os.getenv("DEFAULT_CANDIDATE_K", "10"))


settings = Settings()
