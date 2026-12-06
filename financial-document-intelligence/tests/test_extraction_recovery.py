from decimal import Decimal
from unittest.mock import Mock

import pytest

from financial_document_intelligence.llm.llm_entity_extractor import LLMEntityExtractor, ExtractionDiagnostics
from financial_document_intelligence.extraction.page_extractor import PageExtractor


def field(value, quote, page=1, source="text"):
    return {"value": value, "evidence": {"page_number": page, "source": source, "quote": quote}}


def run(payload):
    llm = Mock()
    llm.generate_json.return_value = payload
    diagnostics = ExtractionDiagnostics()
    result = LLMEntityExtractor(llm=llm).process_document(
        [{"page_number": 1, "text": "Invoice number: INV-001"}], "invoice", diagnostics)
    return result, diagnostics


def test_null_wrapper_does_not_discard_header():
    payload = {
        "invoice_number": field("INV-001", "Invoice number: INV-001"),
        "total_amount": field("null", ""),
        "supplier": field(None, ""),
        "tax_breakdown": [{"tax_rate": field("null", ""), "tax_amount": field("null", "")}],
    }
    result, report = run(payload)
    assert result.invoice_number.value == "INV-001"
    assert result.total_amount is None and result.supplier is None
    assert result.tax_breakdown == []
    assert report.raw_response == payload
    assert any(i.code == "dropped_item" for i in report.issues)


@pytest.mark.parametrize("raw,expected", [("22%", "22"), ("10%", "10"), ("10,5 %", "10.5")])
def test_percentage_recovery(raw, expected):
    result, report = run({"tax_breakdown": [{"tax_rate": field(raw, raw)}]})
    assert result.tax_breakdown[0].tax_rate.value == Decimal(expected)
    assert result.tax_breakdown[0].tax_rate.evidence.quote == raw
    assert report.raw_response["tax_breakdown"][0]["tax_rate"]["value"] == raw
    assert report.issues[0].code == "normalized_percentage"


def test_invalid_optional_field_only():
    result, report = run({"total_amount": field("bad", "Total: bad"), "currency": field("EUR", "EUR")})
    assert result.total_amount is None
    assert result.currency.value == "EUR"
    assert report.issues[0].field_path == "total_amount"


def test_invalid_optional_line_item_amount_preserves_item():
    result, _ = run({"line_items": [{"description": field("Chair", "Chair"), "amount": field("bad", "bad")} ]})
    assert len(result.line_items) == 1
    assert result.line_items[0].description.value == "Chair"
    assert result.line_items[0].amount is None


def test_invalid_required_field_drops_only_one_row():
    result, report = run({"line_items": [
        {"description": field("null", "")},
        {"description": field("Chair", "Chair"), "amount": field("20.00", "20.00")},
    ]})
    assert len(result.line_items) == 1
    assert result.line_items[0].description.value == "Chair"
    assert any(i.code == "dropped_item" and i.field_path == "line_items[0]" for i in report.issues)


def test_unknown_key_excluded_and_reported():
    result, report = run({"invented": 42, "currency": field("EUR", "EUR")})
    assert result.currency.value == "EUR"
    assert report.issues[0].code == "unexpected_field"


def test_valid_response_has_no_repair_issues():
    result, report = run({"total_amount": field("4513.17", "Total: 4513.17")})
    assert result.total_amount.value == Decimal("4513.17")
    assert report.issues == []


def test_page_preserves_raw_response_and_still_verifies_evidence():
    llm = Mock()
    llm.generate_json.return_value = {
        "invoice_number": field("INV-001", "Invoice number: INV-001"),
        "total_amount": field("null", ""),
        "tax_breakdown": [{"tax_rate": field("22%", "22%")},
                          {"tax_rate": field("10%", "10%", page=99)}],
    }
    extractor = PageExtractor(extractor=LLMEntityExtractor(llm=llm))
    result = extractor.process_single_page({"page_number": 1, "text": "Invoice number: INV-001\nVAT 22%"}, "invoice")
    assert result.status == "processed"
    assert result.verified_data.invoice_number.value == "INV-001"
    assert len(result.raw_data.tax_breakdown) == 2
    assert len(result.verified_data.tax_breakdown) == 1
    assert result.verified_data.tax_breakdown[0].tax_rate.value == Decimal("22")
    assert result.raw_response["total_amount"]["value"] == "null"
    assert result.evidence_issues[0].code == "page_not_found"
    assert result.extraction_issues
