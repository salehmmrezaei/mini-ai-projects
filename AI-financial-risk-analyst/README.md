# AI Financial Risk Analyst

A local AI application that helps financial teams explore transaction data, identify activity requiring manual review, and find supporting evidence in internal compliance policies — using natural-language requests.

Built as a hands-on AI Engineer portfolio project with a fictional financial dataset. All inference and data processing run locally.

## What it does

- **Financial analytics:** calculates totals, filters transactions, groups records and ranks results using deterministic operations.
- **Risk monitoring:** applies six verified compliance rules, including grouped cash-deposit patterns, and explains review flags with transaction IDs.
- **Policy Q&A:** retrieves evidence from native, scanned and mixed PDF pages using hybrid RAG.
- **Reliable responses:** returns structured JSON with validated results, policy citations and explicit error or insufficient-evidence states.

## Architecture

![Architecture: validated local LLM routing, deterministic financial and risk analysis, policy retrieval and grounded JSON output](assets/hr-architecture.png)

The LLM interprets requests and orders verified claims. Financial calculations and risk decisions remain deterministic; policy answers use reviewed quotations rather than invented facts.

## Technology stack

![Technology stack: Python, Pydantic, Pandas, Decimal, Ollama, Qwen3, PyMuPDF, Tesseract, MiniLM, ChromaDB, BM25Plus and pytest](assets/hr-technology-stack.png)

## Project structure

![Project structure: application modules, source data, verified rules, tests and evaluation](assets/hr-project-structure.png)

## Results

| Metric | Recorded result |
| --- | ---: |
| Transactions / customers | 615 / 60 |
| Verified review rules / flagged transactions | 6 / 57 |
| Unit and live integration tests | 364 passed |
| End-to-end request evaluation | 25/30 (83.3%) |
| Hybrid retrieval recall@4 | 12/12 (100%) |

These are local development results on a small fictional dataset. A subsequent targeted fix passed one previously failed request; the full benchmark was not rerun. See the [evaluation report](evaluation/RESULTS.md) for all results and limitations.

## Quick start

From this project directory, with Python 3.13, Ollama and Tesseract installed:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r ../requirements.txt
ollama pull qwen3:4b
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
```

Start Ollama locally (`ollama serve` if needed), then run:

```bash
python -m app.main --init-index
python -m app.main 'Why was T00611 flagged? Cite the policy section and transaction ID.'
python -m pytest -q
```

## Current limitations

Some complex requests still fail at the local LLM planning stage, and policy answers are intentionally conservative. This prototype is designed for supervised demonstration, not production compliance decisions. Review flags are not proof of fraud.
