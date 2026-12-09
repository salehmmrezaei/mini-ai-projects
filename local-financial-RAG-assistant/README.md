# FinDoc AI — Local Financial RAG Assistant

**A privacy-focused AI assistant that turns financial policies into searchable knowledge and provides evidence-based answers with traceable sources.**

Built as an end-to-end AI engineering project for financial services, FinDoc AI helps users find information across lending, credit risk, AML/KYC, data protection and operational risk documents. All document processing and model inference run locally, without external LLM APIs.

## Key capabilities

- **Document intelligence:** PDF, TXT and Markdown ingestion, preprocessing and token-based chunking.
- **Advanced retrieval:** semantic search, BM25 keyword search, Reciprocal Rank Fusion (RRF) and Cross-Encoder reranking.
- **Trustworthy responses:** source references, structured outputs, citation ID validation, conflict detection and insufficient-evidence handling.
- **Persistent knowledge base:** local embeddings and ChromaDB storage with duplicate prevention.

## Architecture

![FinDoc AI architecture: document indexing and question answering pipelines](assets/architecture.png)

Documents are indexed separately from question answering. At query time, the application retrieves relevant passages, reranks them and passes selected evidence to a local LLM. A response validator checks source identifiers before returning the answer.

## Results & demonstration

![Initial test results and example answers with citations](assets/test_results.png)

Indexed five synthetic banking documents into 44 chunks. All six initial functional tests returned the expected outcomes, including numerical reasoning, conflicting policies, cross-document retrieval and abstention. These are smoke tests, not a formal accuracy benchmark.

## Technology stack

| Area | Technologies |
|---|---|
| Language & validation | Python, Pydantic |
| Document processing | PyMuPDF, Transformers |
| Embeddings & reranking | Sentence Transformers, MiniLM, Cross-Encoder |
| Retrieval & storage | ChromaDB, BM25, RRF |
| Local generation | Ollama, Qwen3:4b |

## Getting started

**Prerequisites:** Python 3.12 and Ollama.

### 1. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pymupdf pydantic transformers sentence-transformers chromadb rank-bm25 ollama
```

### 2. Download the local LLM

```bash
ollama pull qwen3:4b
```

### 3. Run the application

Ensure Ollama is running and place your documents in `data/documents/`.

```bash
python app/main.py
```

Initial model and dependency downloads require internet access. Document processing and inference run locally.

---

*The NovaBank dataset is fictional and intended for software testing, not financial or regulatory guidance.*
