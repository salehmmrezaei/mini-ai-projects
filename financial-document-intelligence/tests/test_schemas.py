from datetime import date
from decimal import Decimal
import pytest
from pydantic import ValidationError
from financial_document_intelligence.schemas import InvoiceData, Evidence


def test_valid_invoice():
    data = {
        "invoice_number": {
            "value": "INV-2026-001",
            "evidence": {
                "page_number": 1,
                "source": "text",
                "quote": "Invoice Number: INV-2026-001"
            }
        },
        "total_amount": {
            "value": "1220.00",
            "evidence": {
                "page_number": 1,
                "source": "text",
                "quote": "Total: EUR 1220.00"
            }
        }
    }

    invoice = InvoiceData.model_validate(data)

    assert invoice.invoice_number.value == "INV-2026-001"
    assert invoice.total_amount.value == Decimal("1220.00")


def test_missing_fields():
    invoice = InvoiceData()

    assert invoice.due_date is None
    assert invoice.total_amount is None
    assert invoice.line_items == []


def test_invalid_page_number():
    with pytest.raises(ValidationError):
        Evidence(
            page_number=0,
            source="text",
            quote="Total: EUR 1220.00"
        )


def test_missing_evidence():
    with pytest.raises(ValidationError):
        InvoiceData.model_validate({
            "total_amount": {
                "value": "1220.00"
            }
        })


def test_unexpected_field():
    with pytest.raises(ValidationError):
        InvoiceData.model_validate({
            "unexpected_field": "example"
        })


def test_date_conversion():
    invoice = InvoiceData.model_validate({
        "invoice_date": {
            "value": "2026-12-01",
            "evidence": {
                "page_number": 1,
                "source": "text",
                "quote": "Invoice Date: 01/12/2026"
            }
        }
    })

    assert invoice.invoice_date.value == date(2026, 12, 1)
