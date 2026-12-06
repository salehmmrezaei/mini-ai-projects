from decimal import Decimal
from unittest.mock import Mock

import pytest

from financial_document_intelligence.llm.llm_entity_extractor import LLMEntityExtractor
from financial_document_intelligence.schemas import InvoiceData


def test_invoice_extraction():
    mock_llm = Mock()
    mock_llm.generate_json.return_value = {
        "total_amount": {
            "value": "1220.00",
            "evidence": {
                "page_number": 1,
                "source": "text",
                "quote": "Total: EUR 1220.00"
            }
        }
    }

    extractor = LLMEntityExtractor(llm=mock_llm)
    pages = [{
        "page_number": 1,
        "cleaned_text": "Total: EUR 1220.00"
    }]

    result = extractor.process_document(
        pages,
        "invoice"
    )

    assert isinstance(result, InvoiceData)
    assert result.total_amount.value == Decimal("1220.00")
    assert result.total_amount.evidence.page_number == 1
    assert result.due_date is None

    mock_llm.generate_json.assert_called_once()
    assert (
        mock_llm.generate_json.call_args.kwargs["schema"]
        == InvoiceData.model_json_schema()
    )


def test_unsupported_document():
    extractor = LLMEntityExtractor(llm=Mock())

    with pytest.raises(ValueError):
        extractor.process_document(
            [{"page_number": 1}],
            "unknown"
        )


def test_empty_document():
    extractor = LLMEntityExtractor(llm=Mock())

    with pytest.raises(ValueError):
        extractor.process_document([], "invoice")
