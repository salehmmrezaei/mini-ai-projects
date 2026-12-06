
from financial_document_intelligence.schemas import InvoiceData
from financial_document_intelligence.validation.evidence_tracker import EvidenceTracker


def make_field(
    value,
    quote,
    page_number=1,
    source="text"
):

    return {
        "value": value,
        "evidence": {
            "page_number": page_number,
            "source": source,
            "quote": quote
        }
    }


def test_valid_evidence():

    pages = [{
        "page_number": 1,
        "text": "Total: €1.220,00"
    }]

    invoice = InvoiceData.model_validate({
        "total_amount": make_field(
            "1220.00",
            "Total: €1.220,00"
        )
    })

    tracker = EvidenceTracker()

    assert tracker.verify_document(
        invoice,
        pages
    ) == []


def test_incorrect_page():

    pages = [{
        "page_number": 1,
        "text": "Total: €1.220,00"
    }]

    invoice = InvoiceData.model_validate({
        "total_amount": make_field(
            "1220.00",
            "Total: €1.220,00",
            page_number=99
        )
    })

    issues = EvidenceTracker().verify_document(
        invoice,
        pages
    )

    assert len(issues) == 1

    assert issues[0].code == "page_not_found"


def test_invalid_source():

    pages = [{
        "page_number": 1,
        "text": "Total: €1.220,00",
        "tables": []
    }]

    invoice = InvoiceData.model_validate({
        "total_amount": make_field(
            "1220.00",
            "Total: €1.220,00",
            source="tables"
        )
    })

    issues = EvidenceTracker().verify_document(
        invoice,
        pages
    )

    assert len(issues) == 1

    assert issues[0].code == "source_not_found"


def test_hallucinated_quote():

    pages = [{
        "page_number": 1,
        "text": "Total: €1.220,00"
    }]

    invoice = InvoiceData.model_validate({
        "total_amount": make_field(
            "9000.00",
            "Total: €9.000,00"
        )
    })

    issues = EvidenceTracker().verify_document(
        invoice,
        pages
    )

    assert len(issues) == 1

    assert issues[0].code == "quote_not_found"


def test_incorrect_normalized_date():

    pages = [{
        "page_number": 1,
        "text": "Due date: 05/12/2026"
    }]

    invoice = InvoiceData.model_validate({
        "due_date": make_field(
            "2026-11-05",
            "Due date: 05/12/2026"
        )
    })

    issues = EvidenceTracker().verify_document(
        invoice,
        pages
    )

    assert len(issues) == 1

    assert issues[0].code == "value_mismatch"

    assert issues[0].field_path == "due_date"

    assert issues[0].expected_value == "2026-12-05"


def test_nested_table_evidence():

    pages = [{
        "page_number": 2,
        "tables": [
            [
                ["Description", "Quantity", "Amount"],
                ["Office chair", "4", "€942,00"]
            ]
        ]
    }]

    invoice = InvoiceData.model_validate({
        "line_items": [{
            "description": make_field(
                "Office chair",
                "Office chair",
                page_number=2,
                source="tables"
            ),
            "quantity": make_field(
                "4",
                "4",
                page_number=2,
                source="tables"
            ),
            "amount": make_field(
                "900.00",
                "€942,00",
                page_number=2,
                source="tables"
            )
        }]
    })

    issues = EvidenceTracker().verify_document(
        invoice,
        pages
    )

    assert len(issues) == 1

    assert issues[0].field_path == (
        "line_items[0].amount"
    )

    assert issues[0].code == "value_mismatch"

    assert issues[0].expected_value == "942.00"


def test_missing_fields():

    invoice = InvoiceData()

    assert EvidenceTracker().verify_document(
        invoice,
        []
    ) == []


def test_ambiguous_amount():

    text = "Net €1000 VAT €220"

    pages = [{
        "page_number": 1,
        "text": text
    }]

    invoice = InvoiceData.model_validate({
        "subtotal": make_field(
            "1000",
            text
        )
    })

    issues = EvidenceTracker().verify_document(
        invoice,
        pages
    )

    assert len(issues) == 1

    assert issues[0].code == "value_unverifiable"
