# Financial Document Intelligence Assistant

A local AI-powered application that converts financial PDF documents into structured, validated JSON. It combines traditional document processing with large language models (LLMs) to extract financial information while keeping documents on the local machine.

## Key Features

- Processes native, scanned and mixed PDF documents using text extraction, table extraction and OCR.
- Classifies invoices, payslips and financial reports.
- Combines local LLM extraction with rule-based invoice processing.
- Validates financial calculations and flags missing or inconsistent information for human review.
- Preserves source page numbers and supporting text for traceability.

## Architecture

![Financial Document Intelligence Architecture](docs/architecture.png)

## Project Structure

```text
financial-document-intelligence/
├── financial_document_intelligence/
│   ├── __main__.py       # python -m entry point
│   ├── cli.py            # Command-line interface and pipeline composition
│   ├── config.py         # Local model defaults
│   ├── schemas.py        # Shared document and evidence models
│   ├── exporter.py       # JSON output
│   ├── processing/       # PDF loading, inspection, text, tables, OCR, preprocessing
│   ├── extraction/       # Rules, normalization, page extraction and merging
│   ├── llm/              # Ollama client, classification and structured extraction
│   └── validation/       # Evidence tracking and financial checks
├── tests/                # Unit and PDF integration tests
├── examples/             # Local sample PDFs
├── docs/                 # Architecture diagram
├── outputs/              # Existing example exports and local results
├── main.py               # Direct CLI launcher
└── pyproject.toml        # Dependencies, packaging, CLI entry point and pytest config
```

Application and test imports use the `financial_document_intelligence` package.
Shared schemas remain at the package root so every processing stage uses the same models.

## Technology Stack

Python · Ollama (Qwen3 4B) · PyMuPDF · pdfplumber · Tesseract OCR · Pillow · Pydantic · Pytest

## How to Run

From the repository root, enter the project and install it with its test dependencies:

```bash
cd financial-document-intelligence
python -m pip install -e ".[test]"
```

Install [Ollama](https://ollama.com/) and [Tesseract OCR](https://tesseract-ocr.github.io/tessdoc/Installation.html) on your system. Ensure Ollama is running, then download the local model:

```bash
ollama pull qwen3:4b
```

Run the application with a local sample invoice in `examples/test.pdf`:

```bash
python -m financial_document_intelligence examples/test.pdf -o outputs/result.json
```

The application saves the extracted financial data, source evidence and validation results in `outputs/result.json`. Once the model is downloaded, inference runs locally without a paid LLM API.

## Tests

From the repository root:

```bash
financial-document-intelligence/.venv/bin/python -m pytest financial-document-intelligence/tests
```

Pytest configures the package import path automatically. Tests use mocked LLM
responses; Ollama does not need to be running. PDF integration tests use
`examples/test.pdf` when present and require the relevant PDF/OCR dependencies.

## Example Result

The included six-page synthetic invoice produced 74 evidence-supported fields, with 20 financial checks passed, 4 skipped and none failed. The application flagged the document for review because of OCR-derived content and unspecified discounts.

## Project Goal

Demonstrate practical AI engineering through modular architecture, local LLM integration, document intelligence and reliable, explainable financial data extraction.
