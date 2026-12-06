# Sample documents

Place local sample PDFs here. The synthetic invoice used by the optional PDF
integration tests is `test.pdf`. This synthetic fixture is versioned; other local
PDF files are ignored by the repository.

From the project directory:

```bash
python -m financial_document_intelligence examples/test.pdf -o outputs/result.json
```

Tests that use this sample skip when it is unavailable.
