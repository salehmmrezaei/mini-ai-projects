from datetime import date
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

import pytest

from financial_document_intelligence.schemas import InvoiceData
from financial_document_intelligence.extraction.invoice_rule_extractor import InvoiceRuleExtractor, reconcile_invoice
from financial_document_intelligence.extraction.page_extractor import PageExtractor


def make_field(value, quote, page=1, source="text"):
    return {"value": value, "evidence": {"page_number": page,
            "source": source, "quote": quote}}


def test_multiline_header_and_dates():
    page = {"page_number": 1, "text": "Invoice number: INV-001\nInvoice date: 05/11/2026\n"
            "Due date: 05/12/2026\nCurrency: EUR\nSUPPLIER\nExample Supplier Ltd.\n"
            "BILL TO / CUSTOMER\nExample Customer Ltd."}
    data = InvoiceRuleExtractor().extract(page)
    assert data.invoice_number.value == "INV-001"
    assert data.invoice_date.value == date(2026, 11, 5)
    assert data.due_date.value == date(2026, 12, 5)
    assert data.currency.value == "EUR"
    assert data.supplier.value == "Example Supplier Ltd."
    assert data.customer.value == "Example Customer Ltd."
    assert data.supplier.evidence.page_number == 1


def test_multiline_financial_summary():
    page = {"page_number": 5, "text": "Subtotal before discounts\n€3.791,90\nTotal discount\n-€73,40\n"
            "Net subtotal (taxable amount)\n€3.718,50\nTotal VAT amount\n€794,67\n"
            "Grand total (including VAT)\n€4.513,17\nAmount paid\n€1.500,00\nOutstanding balance\n€3.013,17"}
    data = InvoiceRuleExtractor().extract(page)
    assert data.subtotal_before_discounts.value == Decimal("3791.90")
    assert data.total_discount.value == Decimal("-73.40")
    assert data.subtotal.value == Decimal("3718.50")
    assert data.tax_amount.value == Decimal("794.67")
    assert data.total_amount.value == Decimal("4513.17")
    assert data.amount_paid.value == Decimal("1500.00")
    assert data.amount_due.value == Decimal("3013.17")


def test_native_line_rows_and_blank_discount():
    page = {"page_number": 2, "tables": [[
        ["Item", "Description", "Qty", "Unit price\n(EUR)", "Discount\n(EUR)", "VAT\nrate", "Line total\n(EUR)"],
        ["A01", "Chair", "4", "€245,50", "-€40,00", "22%", "€942,00"],
        ["A02", "Desk", "2", "€625,25", "", "22%", "€1.250,50"],
        ["A03", "Lamp", "1", "€20,00", "€0,00", "22%", "€20,00"],
    ]]}
    data = InvoiceRuleExtractor().extract(page)
    assert len(data.line_items) == 3
    assert data.line_items[0].discount.value == Decimal("-40.00")
    assert data.line_items[1].discount is None
    assert data.line_items[2].discount.value == Decimal("0.00")
    assert data.line_items[0].amount.value == Decimal("942.00")
    assert data.line_items[0].tax_rate.value == Decimal("22")
    assert data.line_items[0].amount.evidence.source == "tables"
    assert data.tax_breakdown == []


def test_vat_rows_have_exact_decimal_values():
    page = {"page_number": 5, "tables": [[
        ["VAT rate", "Taxable base", "VAT amount", "Total incl. VAT"],
        ["22%", "€3.523,50", "€775,17", "€4.298,67"],
        ["10%", "€195,00", "€19,50", "€214,50"],
    ]]}
    data = InvoiceRuleExtractor().extract(page)
    assert len(data.tax_breakdown) == 2
    second = data.tax_breakdown[1]
    assert second.taxable_amount.value == Decimal("195.00")
    assert second.tax_amount.value == Decimal("19.50")
    assert second.total_amount.value == Decimal("214.50")


def test_schedule_total_is_not_document_total():
    page = {"page_number": 2, "text": "Schedule A net line total\n€3.302,50\nReceipt payment date: 2026-01-01"}
    data = InvoiceRuleExtractor().extract(page)
    assert data.subtotal is None
    assert data.total_amount is None
    assert data.invoice_date is None


def test_conflicting_scalar_values_not_silently_overwritten():
    llm = InvoiceData.model_validate({"total_amount": make_field("100.00", "Total: €100,00")})
    rule = InvoiceData.model_validate({"total_amount": make_field("120.00", "Grand total: €120,00")})
    data, issues = reconcile_invoice(llm, rule)
    assert data.total_amount is None
    assert issues[0].code == "scalar_conflict"


def test_rate_only_tax_row_removed():
    llm = InvoiceData.model_validate({"tax_breakdown": [{"tax_rate": make_field("22", "22%")}]})
    data, issues = reconcile_invoice(llm, InvoiceData())
    assert data.tax_breakdown == []
    assert issues[0].code == "rate_only_tax_row_excluded"


def test_page_fallback_keeps_raw_llm_data():
    llm = Mock()
    llm.process_document.return_value = InvoiceData()
    page = {"page_number": 1, "text": "Invoice number: INV-001\nGrand total: €1.220,00"}
    result = PageExtractor(extractor=llm, invoice_rules=InvoiceRuleExtractor()).process_single_page(page, "invoice")
    assert result.status == "processed"
    assert result.raw_data.invoice_number is None
    assert result.llm_verified_data.invoice_number is None
    assert result.verified_data.invoice_number.value == "INV-001"
    assert result.verified_data.total_amount.value == Decimal("1220.00")
    assert result.rule_evidence_issues == []
    assert any(i.code == "rule_fallback" for i in result.hybrid_issues)


def test_llm_failure_still_keeps_verified_rule_values():
    llm = Mock()
    llm.process_document.side_effect = ConnectionError("Ollama unavailable")
    result = PageExtractor(extractor=llm, invoice_rules=InvoiceRuleExtractor()).process_single_page(
        {"page_number": 1, "text": "Invoice number: INV-001"}, "invoice")
    assert result.status == "failed"
    assert result.error is not None
    assert result.verified_data.invoice_number.value == "INV-001"


def test_synthetic_pdf_native_pages():
    pdf = Path(__file__).resolve().parents[1] / "examples" / "test.pdf"
    if not pdf.exists():
        pytest.skip("Place the six-page synthetic invoice at examples/test.pdf.")
    import pymupdf
    import pdfplumber
    llm = Mock()
    llm.process_document.return_value = InvoiceData()
    extractor = PageExtractor(extractor=llm, invoice_rules=InvoiceRuleExtractor())
    with pymupdf.open(pdf) as native, pdfplumber.open(pdf) as tables:
        if len(native) != 6 or "INV-2026-00482" not in native[0].get_text():
            pytest.skip("test.pdf is not the expected synthetic invoice.")
        pages = [{"page_number": n+1, "text": native[n].get_text(),
                  "tables": tables.pages[n].extract_tables()} for n in (0, 1, 4)]
    # No OCR or model calls: deterministic recovery with empty mocked LLM output.
    results = [extractor.process_single_page(p, "invoice") for p in pages]
    assert all(r.status == "processed" and not r.rule_evidence_issues for r in results)
    header, lines, totals = [r.verified_data for r in results]
    assert header.invoice_number.value == "INV-2026-00482"
    assert header.due_date.value == date(2026, 12, 5)
    assert len(lines.line_items) == 5
    assert totals.subtotal.value == Decimal("3718.50")
    assert totals.total_amount.value == Decimal("4513.17")
    assert len(totals.tax_breakdown) == 2
    assert totals.tax_breakdown[1].taxable_amount.value == Decimal("195.00")
