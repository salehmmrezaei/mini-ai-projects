"""Conservative OCR fallback for English invoice rows with explicit VAT/price columns.

Only parse rows actually present in OCR text. Never reconstruct missing digits
from totals, repair item codes, or invent a discount from arithmetic.
"""
import re
import unicodedata
from decimal import Decimal

from financial_document_intelligence.schemas import InvoiceLineItem
from financial_document_intelligence.extraction.normalizer import Normalizer

HEADER = re.compile(
    r"\bitem\s+description\s+(?:qty|quantity)\s+unit\s+price\s+"
    r"discount\s+(?:vat|tax)(?:\s+rate)?\s+line\s+total\b", re.I
)
# Require a visible monetary symbol for OCR prices, so the adjacent quantity,
# discount, and VAT cannot silently be interpreted as each other.
MONEY = r"[+\-−]?\s*[€£$₹¥]\s*\d+(?:[.,]\d+)*"
ROW = re.compile(
    rf"^(?P<item_code>[A-Za-z0-9][A-Za-z0-9._/-]*)\s+"
    rf"(?P<description>.+?)\s+(?P<quantity>\d+(?:[.,]\d{{1,2}})?)\s+"
    rf"(?P<unit_price>{MONEY})(?:\s+(?P<discount>{MONEY}))?\s+"
    rf"(?P<tax_rate>\d+(?:[.,]\d+)?)\s*%\s+(?P<amount>{MONEY})\s*$"
)
CURRENCY = re.compile(r"\b(?:prices|amounts)\s+in\s+([A-Z]{3})\b", re.I)
SYMBOLS = {"€": "EUR", "£": "GBP", "₹": "INR"}


def row_matches(text: str):
    """Only inspect lines below an explicit matching header."""
    text = unicodedata.normalize("NFKC", text)
    header = HEADER.search(text)
    if header is None:
        return []
    rows = []
    for line in text[header.end():].splitlines():
        line = line.strip()
        if re.search(r"\b(?:subtotal|net line total|grand total|continued on page)\b", line, re.I):
            break
        match = ROW.fullmatch(line)
        if match and any(c.isalpha() for c in match['description']):
            rows.append(match)
    return rows


def has_invoice_rows(text: str) -> bool:
    return bool(row_matches(text))


def extract_ocr_items(page: dict, normalizer: Normalizer) -> list[InvoiceLineItem]:
    """Choose one OCR representation, not the union of duplicate readings."""
    method = page.get("extraction_method")
    sources = ["ocr_text"]
    if method == "ocr":
        sources.insert(0, "text")
    candidates = []
    for source in sources:
        text = page.get(f"cleaned_{source}") or page.get(source) or ""
        rows = row_matches(text)
        if rows:
            candidates.append((source, text, rows))
    if not candidates:
        return []
    # Prefer the representation with more rows; tie: primary OCR text.
    source, text, rows = max(candidates, key=lambda x: len(x[2]))
    declared = {m.upper() for m in CURRENCY.findall(text)}
    expected_currency = next(iter(declared)) if len(declared) == 1 else None

    def monetary_value(raw):
        if not raw:
            return None
        symbol = next((c for c in raw if c in '€£$₹¥'), None)
        if expected_currency:
            code = SYMBOLS.get(symbol)
            if code and code != expected_currency:
                return None
            if symbol == '$' and expected_currency not in {'USD','CAD','AUD','NZD'}:
                return None
            if symbol == '¥' and expected_currency not in {'JPY','CNY'}:
                return None
        return normalizer.normalize_amount(raw)

    def wrap(value, quote):
        if value is None or not quote:
            return None
        return {"value": value, "evidence": {"page_number": page["page_number"],
                "source": source, "quote": quote.strip()}}

    items = []
    for row in rows:
        amount = monetary_value(row['amount'])
        if amount is None:
            continue
        # First-line description is preserved; continuation descriptions may
        # require a layout-aware parser, and are not fabricated here.
        fields = {
            'item_code': wrap(row['item_code'], row['item_code']),
            'description': wrap(row['description'].strip(), row['description']),
            'quantity': wrap(normalizer.normalize_amount(row['quantity']), row['quantity']),
            'unit_price': wrap(monetary_value(row['unit_price']), row['unit_price']),
            'discount': wrap(monetary_value(row['discount']), row['discount']),
            'tax_rate': wrap(Decimal(row['tax_rate'].replace(',', '.')), row['tax_rate'] + '%') if row['tax_rate'] else None,
            'amount': wrap(amount, row['amount']),
        }
        # Preserve whitespace before the percent sign if present in OCR.
        rate_end = row.end('tax_rate')
        pct = row.string.index('%', rate_end)
        fields['tax_rate']['evidence']['quote'] = row.string[row.start('tax_rate'):pct+1]
        items.append(InvoiceLineItem.model_validate(fields))
    return items
