# TrustRAG

**Confidence-Aware Adaptive Retrieval-Augmented Generation**

TrustRAG is a RAG system that evaluates the quality and sufficiency of retrieved evidence, estimates whether a question can be answered reliably, and decides whether to **Answer**, **Retrieve** again, or **Abstain**.

## Milestones

- **M1 — Foundation: Python, NLP and RAG fundamentals**
  - Embedding-based semantic search over 5 sentences using `sentence-transformers`, `numpy`, and `scikit-learn`.
  - Run the M1 demo:
    ```powershell
    .\.venv\Scripts\python.exe research/experiments/m1_semantic_search.py --query "How do machines understand text?"
    ```

- **M2 — Document ingestion and chunking**
  - PDF extraction (`PyMuPDF`), regex text cleaning, and fixed/recursive overlapping chunking with page & document metadata (`backend/app/ingestion/`).
  - Run the M2 demo:
    ```powershell
    .\.venv\Scripts\python.exe research/experiments/m2_ingest_pdf.py
    ```
  - Run ingestion tests:
    ```powershell
    .\.venv\Scripts\pytest.exe tests/test_ingestion.py
    ```

- **M4 — Hybrid retrieval and reranking**
  - Dense FAISS search, sparse BM25 search, Reciprocal Rank Fusion (RRF), Cross-Encoder reranking (`backend/app/retrieval/`), and Recall@K / MRR / nDCG evaluation (`backend/app/evaluation/metrics.py`).
  - Run the M4 comparison demo:
    ```powershell
    .\.venv\Scripts\python.exe research/experiments/m4_hybrid_retrieval.py
    ```
  - Run retrieval tests:
    ```powershell
    .\.venv\Scripts\pytest.exe tests/test_retrieval.py
    ```

- **M5 — Basic RAG and LLM integration** *(Current)*
  - Conventional RAG baseline with grounded prompting, source attribution, Ollama & Hugging Face LLM clients (`backend/app/generation/`), and FastAPI backend (`backend/app/main.py`, `backend/app/api/`).
  - Run the FastAPI server (from `backend/`):
    ```powershell
    ..\.venv\Scripts\uvicorn.exe app.main:app --reload
    ```
  - Run the M5 CLI demo:
    ```powershell
    .\.venv\Scripts\python.exe research/experiments/m5_basic_rag.py --pdf "D:\Downloads\Paper 1.pdf" --query "What is ASET?" --show-prompt
    ```
  - Run all tests:
    ```powershell
    .\.venv\Scripts\pytest.exe tests/ -v
    ```
