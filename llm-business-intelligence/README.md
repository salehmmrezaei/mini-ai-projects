# LLM Business Intelligence

**Local AI for business document analysis**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![Ollama](https://img.shields.io/badge/LLM-Ollama-222222) ![Qwen3](https://img.shields.io/badge/Model-Qwen3%3A4B-6554C0) ![Pydantic](https://img.shields.io/badge/Validation-Pydantic-DF3A73) ![Status](https://img.shields.io/badge/Status-Prototype-2E8B57)

## Overview

A local AI application that turns business documents into structured, actionable information. Users ask questions in natural language, and the system automatically selects the appropriate analysis tasks, processes the document, and exports the results as JSON.

Designed for Italian and English invoices and emails, the project demonstrates how language models can support routine business analysis while keeping document processing local by default.

## What it can do

| Capability | Business use case |
| --- | --- |
| Classification | Identify document type and language |
| Information extraction | Retrieve customer details, prices and other fields |
| Summarization | Highlight important facts and business requirements |
| Question answering | Find specific information in a document |
| Reasoning | Compare values, assess conditions and calculate amounts |

Multiple tasks can be selected from a single request. Unclear or unsupported requests trigger a clarification question.

## How it works

```mermaid
flowchart TD
    A[TXT document + user request] --> B[Input validation]
    B --> C[LLM task router]
    C -->|Unclear or unsupported| D[Clarification request]
    C -->|Supported| E[Task registry]
    E --> F[Local LLM execution]
    F --> G[Schema and evidence checks]
    G -->|Retryable failure| H{Attempts remaining?}
    H -->|Yes| F
    H -->|No| I[Raise error]
    G -->|Valid| J[Consolidated response]
    D --> J
    J --> K[JSON export]
    classDef input fill:#dbeafe,stroke:#2563eb,color:#172554;
    classDef ai fill:#ede9fe,stroke:#7c3aed,color:#2e1065;
    classDef check fill:#fef3c7,stroke:#d97706,color:#451a03;
    classDef output fill:#dcfce7,stroke:#16a34a,color:#052e16;
    class A input;
    class C,E,F ai;
    class B,G,H check;
    class D,J,K output;
```

The router determines **what to do** from the user's request. The task registry selects the corresponding prompt and output schema. The same local model executes each selected task independently against the document.

## Reliability and traceability

- **Input checks:** TXT format, UTF-8 decoding, 2 MB file limit and basic prompt-injection pattern screening.
- **Structured output:** Pydantic validates model responses against task-specific schemas.
- **Source evidence:** Exact quotations are checked for extraction, question answering and reasoning.
- **Recovery:** Up to three attempts for schema errors, invalid evidence or timeouts; correction feedback is supplied for validation failures.

## Example

The included sample invoice contains two notebooks priced at EUR 5.00 each, with a total due of EUR 10.00.

**User request:** How many notebooks are there in the invoice?

**Task selected:** Question answering (`qa`)

**Example result excerpt:**

```json
{
    "question": "How many notebooks are there in the invoice?",
    "answer": "2",
    "evidence": [
        {"quote": "Items: 2 notebooks at EUR 5.00 each"}
    ]
}
```

The complete JSON response also includes the source file, original request, routing decision, task instructions and execution status.

## Run locally

Requires Python 3.10+ and [Ollama](https://ollama.com/). Start Ollama if it is not already running.

```bash
# Clone the project branch
git clone --branch llm-business-intelligence https://github.com/salehmmrezaei/mini-ai-projects.git
cd mini-ai-projects/llm-business-intelligence

# Create an environment and install dependencies
python -m venv .venv
source .venv/bin/activate
pip install ollama 'pydantic>=2' httpx

# Download the local model and run the application
ollama pull qwen3:4b
python app/main.py
```

The application reads `data/test.txt`, prompts for a request and saves its response to `outputs/result.json` (overwritten on each run). Model and retry settings are configurable in `app/config.py`.

---

**Skills demonstrated:** Python · Local LLM integration · Prompt engineering · Task orchestration · Structured outputs · Data validation · Error recovery · Business document intelligence
