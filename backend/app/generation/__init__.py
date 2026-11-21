"""Answer generation and LLM client package for TrustRAG."""

from app.generation.answer_generator import (
    AnswerGenerator,
    RAGAnswer,
    SourceReference,
    build_context_block,
    build_grounded_prompt,
)
from app.generation.llm_client import (
    HuggingFaceClient,
    LLMClient,
    LLMClientError,
    OllamaClient,
    create_llm_client,
)

__all__ = [
    "AnswerGenerator",
    "HuggingFaceClient",
    "LLMClient",
    "LLMClientError",
    "OllamaClient",
    "RAGAnswer",
    "SourceReference",
    "build_context_block",
    "build_grounded_prompt",
    "create_llm_client",
]
