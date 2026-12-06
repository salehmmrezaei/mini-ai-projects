from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

import pytest
from financial_document_intelligence.schemas import InvoiceData
from financial_document_intelligence.extraction.normalizer import Normalizer
from financial_document_intelligence.validation.evidence_tracker import EvidenceTracker
from financial_document_intelligence.extraction.invoice_rule_extractor import InvoiceRuleExtractor, reconcile_invoice
from financial_document_intelligence.extraction.ocr_line_items import extract_ocr_items, has_invoice_rows

HEADER = 'Prices in EUR\nItem Description Qty Unit price Discount VAT Line total\n'
ROWS = ('B06 Floor protection mat 4 £52,795 22% €211,00\n'
        'Clear finish, 120 x 90 cm\n'
        'BO7 Cable management kit 8 €15,50 -€4,00 22% €120,00\n'
        'BOs Printed installation guide 10 €8,50 10% €85,00\n'
        'Schedule B net line total €416,00')


def make_page(text=HEADER + ROWS, **kwargs):
    return {'page_number': 3, 'extraction_method': 'ocr', 'text': text, **kwargs}


def test_ocr_row_extraction():
    data = InvoiceRuleExtractor().extract(make_page())
    assert len(data.line_items) == 3
    assert [i.amount.value for i in data.line_items] == list(map(Decimal, ('211', '120', '85')))
    assert sum(i.amount.value for i in data.line_items) == Decimal('416')
    assert data.subtotal is None
    assert data.tax_breakdown == []


def test_wrong_currency_not_repaired():
    item = extract_ocr_items(make_page(), Normalizer())[0]
    assert item.unit_price is None
    assert item.quantity.value == Decimal('4')
    assert item.amount.value == Decimal('211')


def test_raw_codes_preserved():
    items = extract_ocr_items(make_page(), Normalizer())
    assert [i.item_code.value for i in items] == ['B06', 'BO7', 'BOs']


def test_blank_discount_is_not_zero():
    items = extract_ocr_items(make_page(), Normalizer())
    assert items[0].discount is None
    assert items[1].discount.value == Decimal('-4.00')
    assert items[2].discount is None


def test_no_header_no_rows():
    assert not has_invoice_rows(ROWS)
    assert extract_ocr_items(make_page(ROWS), Normalizer()) == []


def test_alternate_ocr_not_duplicated():
    page = make_page(ocr_text=HEADER + ROWS)
    assert len(extract_ocr_items(page, Normalizer())) == 3


def test_alternate_used_when_primary_has_no_rows():
    page = make_page('Separate columns', ocr_text=HEADER + ROWS)
    items = extract_ocr_items(page, Normalizer())
    assert len(items) == 3
    assert all(i.description.evidence.source == 'ocr_text' for i in items)


def test_evidence_and_review_flag():
    page = make_page()
    data = InvoiceRuleExtractor().extract(page)
    assert EvidenceTracker().verify_document(data, [page]) == []
    merged, issues = reconcile_invoice(InvoiceData(), data)
    assert len(merged.line_items) == 3
    assert any(i.code == 'ocr_rows_selected' for i in issues)


def test_native_table_precedence():
    page = make_page(tables=[[
        ['Item', 'Description', 'Qty', 'Unit price', 'Discount', 'VAT rate', 'Line total'],
        ['A01', 'Native item', '1', '€5,00', None, '22%', '€5,00']]])
    data = InvoiceRuleExtractor().extract(page)
    assert len(data.line_items) == 1
    assert data.line_items[0].description.evidence.source == 'tables'


def test_real_scanned_pdf():
    import shutil
    if not shutil.which('tesseract'):
        pytest.skip('Tesseract not installed')
    pdf = Path(__file__).resolve().parents[1] / 'examples' / 'test.pdf'
    if not pdf.exists():
        pytest.skip('Synthetic examples/test.pdf not available')
    import pymupdf
    from financial_document_intelligence.processing.ocr_processor import OCRProcessor
    with pymupdf.open(pdf) as doc:
        if len(doc) != 6 or 'INV-2026-00482' not in doc[0].get_text():
            pytest.skip('Not the expected synthetic invoice')
        page = OCRProcessor().process_single_page(doc[2])
    data = InvoiceRuleExtractor().extract(page)
    # OCR versions can vary; this is a real fixture acceptance test, not a
    # guarantee that every Tesseract build will recover all these values.
    assert len(data.line_items) == 3
    assert sum(i.amount.value for i in data.line_items) == Decimal('416')
    assert EvidenceTracker().verify_document(data, [page]) == []


def test_layout_retry_preserves_primary(monkeypatch):
    from financial_document_intelligence.processing.ocr_processor import OCRProcessor
    processor = OCRProcessor()
    processor.page_to_image = Mock(return_value=object())
    processor.preprocess_image = Mock(return_value=object())
    processor.extract_text = Mock(side_effect=[(HEADER, 80.0), (HEADER + ROWS, 85.0)])
    result = processor.process_single_page(Mock(number=2))
    assert result['text'] == HEADER
    assert result['ocr_text'] == HEADER + ROWS
    assert result['ocr_table_confidence'] == 85.0
    assert result['ocr_confidence'] == 80.0
