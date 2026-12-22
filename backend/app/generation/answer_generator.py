"""Context construction, grounded prompting, and source-attributed answer generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from app.generation.llm_client import LLMClient
from app.retrieval.models import RetrievedChunk


@dataclass(frozen=True)
class SourceReference:
    """A traceable citation pointing back to a retrieved document chunk."""

    source_id: str
    chunk_id: str
    document_name: str
    page_number: int
    score: float
    retriever: str
    excerpt: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class RAGAnswer:
    """Generated answer paired with its source citations and prompt metadata."""

    question: str
    answer: str
    sources: list[SourceReference]
    model_name: str

    def to_dict(self) -> dict[str, object]:
        return {
            "question": self.question,
            "answer": self.answer,
            "model_name": self.model_name,
            "sources": [s.to_dict() for s in self.sources],
        }


def build_context_block(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into numbered, source-labeled context blocks."""
    blocks: list[str] = []
    for idx, item in enumerate(chunks, start=1):
        c = item.chunk
        header = f"[Source {idx}] (doc: {c.document_name}, page: {c.page_number}, id: {c.chunk_id})"
        blocks.append(f"{header}\n{c.text.strip()}")
    return "\n\n".join(blocks)


def build_grounded_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """Construct a strict grounded-generation prompt with inline citation instructions."""
    context = build_context_block(chunks)
    return (
        "You are TrustRAG, a careful research assistant.\n"
        "Answer the question concisely and directly using ONLY the provided context passages.\n"
        "Do not start with phrases like 'According to the context' or 'Based on the provided passages'.\n"
        "Cite your claims inline using the bracketed source tags, e.g. [Source 1].\n"
        "If the context does not contain enough information to answer, say so clearly.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question.strip()}\n"
        "Answer:"
    )


def _to_source_references(chunks: list[RetrievedChunk], max_excerpt: int = 240) -> list[SourceReference]:
    refs: list[SourceReference] = []
    for idx, item in enumerate(chunks, start=1):
        c = item.chunk
        excerpt = c.text.replace("\n", " ").strip()
        if len(excerpt) > max_excerpt:
            excerpt = excerpt[: max_excerpt - 3].rstrip() + "..."
        refs.append(
            SourceReference(
                source_id=f"Source {idx}",
                chunk_id=c.chunk_id,
                document_name=c.document_name,
                page_number=c.page_number,
                score=round(float(item.score), 4),
                retriever=item.retriever,
                excerpt=excerpt,
            )
        )
    return refs


class AnswerGenerator:
    """Conventional RAG answer generator (M5 baseline, no confidence gating yet)."""

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm_client = llm_client

    def generate(
        self,
        question: str,
        retrieved_chunks: list[RetrievedChunk],
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> RAGAnswer:
        """Generate a grounded answer with source references from retrieved chunks."""
        if not retrieved_chunks:
            return RAGAnswer(
                question=question,
                answer="No relevant passages were found in the indexed documents.",
                sources=[],
                model_name=self.llm_client.model_name,
            )

        prompt = build_grounded_prompt(question, retrieved_chunks)
        answer_text = self.llm_client.generate(
            prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return RAGAnswer(
            question=question,
            answer=answer_text,
            sources=_to_source_references(retrieved_chunks),
            model_name=self.llm_client.model_name,
        )
