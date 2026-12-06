# Financial Document Intelligence Assistant

A local AI-powered application that converts financial PDF documents into structured, validated JSON. It combines traditional document processing with large language models (LLMs) to extract financial information while keeping documents on the local machine.

## Key Features

- Processes native, scanned and mixed PDF documents using text extraction, table extraction and OCR.
- Classifies invoices, payslips and financial reports.
- Combines local LLM extraction with rule-based invoice processing.
- Validates financial calculations and flags missing or inconsistent information for human review.
- Preserves source page numbers and supporting text for traceability.

## Architecture

![Financial Document Intelligence Architecture](architecture.png)

## Technology Stack

Python · Ollama (Qwen3 4B) · PyMuPDF · pdfplumber · Tesseract OCR · Pillow · Pydantic · Pytest

## How to Run

From the repository root, install the Python dependencies:

```bash
pip install -r requirements.txt
```

Install [Ollama](https://ollama.com/) and [Tesseract OCR](https://tesseract-ocr.github.io/tessdoc/Installation.html) on your system. Ensure Ollama is running, then download the local model:

```bash
ollama pull qwen3:4b
```

Run the application with the included synthetic test invoice:

```bash
cd financial-document-intelligence
python main.py test.pdf -o result.json
```

The application saves the extracted financial data, source evidence and validation results in `result.json`. Once the model is downloaded, inference runs locally without a paid LLM API.

## Example Result

The included six-page synthetic invoice produced 74 evidence-supported fields, with 20 financial checks passed, 4 skipped and none failed. The application flagged the document for review because of OCR-derived content and unspecified discounts.

## Project Goal

Demonstrate practical AI engineering through modular architecture, local LLM integration, document intelligence and reliable, explainable financial data extraction.
