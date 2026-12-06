"""Conservative, evidence-preserving invoice rules for explicit labels and tables.

No model calls, no inferred financial totals. Unrecognized layouts are left to
semantic extraction. Numeric parsing uses the project's existing Normalizer.
"""
import re
import unicodedata
from collections import defaultdict
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel

from financial_document_intelligence.extraction.normalizer import Normalizer
from financial_document_intelligence.extraction.ocr_line_items import extract_ocr_items
from financial_document_intelligence.schemas import InvoiceData, InvoiceLineItem, TaxBreakdown


class HybridIssue(BaseModel):
    field_path: str
    code: Literal["rule_fallback", "scalar_conflict", "native_table_selected",
                  "rate_only_tax_row_excluded", "rule_error", "ocr_rows_selected"]
    message: str
    llm_value: str | None = None
    rule_value: str | None = None


# Full label matches only; avoid page/schedule totals, receipt dates and balance
# amounts being interpreted as invoice totals.
LABELS = {
    "invoice_number": (r"invoice (?:number|no\.?|id)|invoice\s*#", "id"),
    "invoice_date": (r"invoice date|issue date|date of issue", "date"),
    "due_date": (r"due date|payment due date", "date"),
    "supplier": (r"supplier|seller|vendor|issued by", "name"),
    "customer": (r"customer|bill to(?:\s*/\s*customer)?|billed to|buyer", "name"),
    "currency": (r"(?:invoice )?currency", "currency"),
    "subtotal_before_discounts": (r"subtotal before discounts", "amount"),
    "total_discount": (r"total discount(?:s)?", "amount"),
    "subtotal": (r"net subtotal(?:\s*\(taxable amount\))?|net total|subtotal after discounts", "amount"),
    "tax_amount": (r"total (?:vat|tax|gst)(?: amount)?", "amount"),
    "total_amount": (r"grand total(?:\s*\(including (?:vat|tax)\))?|invoice total|total amount", "amount"),
    "amount_paid": (r"amount paid|payment received|amount received", "amount"),
    "amount_due": (r"outstanding balance|amount due|balance due", "amount"),
}

LINE_HEADERS = {
    "item_code": {"item", "item code", "sku", "code", "product code"},
    "description": {"description", "item description", "product description", "service"},
    "quantity": {"qty", "quantity", "units"},
    "unit_price": {"unit price", "price per unit"},
    "discount": {"discount", "line discount"},
    "tax_rate": {"vat rate", "tax rate", "gst rate", "vat %", "tax %"},
    "amount": {"line total", "line amount", "net amount"},
}
TAX_HEADERS = {
    "tax_rate": {"vat rate", "tax rate", "gst rate"},
    "taxable_amount": {"taxable base", "taxable amount", "tax base"},
    "tax_amount": {"vat amount", "tax amount", "gst amount"},
    "total_amount": {"total incl. vat", "total incl vat", "total including vat", "total including tax"},
}


def clean(text):
    return unicodedata.normalize("NFKC", str(text or "")).strip()


def header(text):
    text = " ".join(clean(text).casefold().split())
    return re.sub(r"\s*\([a-z]{3}\)$", "", text).strip()


def columns(row, aliases):
    headers = [header(cell) for cell in row]
    result = {}
    for key, names in aliases.items():
        matches = [i for i, value in enumerate(headers) if value in names]
        if len(matches) == 1:
            result[key] = matches[0]
    return result


def field(value, quote, page_number, source):
    if value is None or not str(value).strip() or not quote.strip():
        return None
    return {"value": value, "evidence": {"page_number": page_number,
            "source": source, "quote": quote}}


class InvoiceRuleExtractor:
    def __init__(self, normalizer: Normalizer | None = None):
        self.normalizer = normalizer if normalizer is not None else Normalizer()

    def parse(self, raw, kind):
        raw = clean(raw)
        if not raw:
            return None
        if kind == "amount":
            return self.normalizer.normalize_amount(raw)
        if kind == "date":
            return self.normalizer.normalize_date(raw)
        if kind == "currency":
            return self.normalizer.normalize_currency(raw)
        if kind == "rate":
            match = re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*%", raw)
            return Decimal(match.group(1).replace(",", ".")) if match else None
        if kind == "id":
            return raw if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", raw) else None
        if kind == "name":
            # Require letters and reject likely labels/placeholders. This is
            # intentionally limited to explicit labeled party names.
            if not any(c.isalpha() for c in raw) or len(raw) > 160:
                return None
            if re.match(r"(?i)^(?:invoice|due date|payment terms|vat id|currency|supplier|customer|bill to|\(?fictional\)?)(?:\b|$)", raw):
                return None
            return raw
        return raw

    def scalar_fields(self, page):
        candidates = defaultdict(list)
        for source in ("text", "native_text", "ocr_text"):
            text = page.get(f"cleaned_{source}") or page.get(source) or ""
            lines = [clean(line) for line in text.splitlines()]
            for i, line in enumerate(lines):
                for name, (label, kind) in LABELS.items():
                    # Inline fields must have a separator. Otherwise require
                    # an exact label line and take the next nonempty line.
                    inline = re.fullmatch(rf"(?:{label})\s*:\s*(.+)", line, re.I)
                    if inline:
                        raw, quote = inline.group(1), line
                    elif re.fullmatch(rf"(?:{label})\s*:?", line, re.I):
                        j = i + 1
                        while j < len(lines) and not lines[j]:
                            j += 1
                        if j >= len(lines):
                            continue
                        raw, quote = lines[j], "\n".join(lines[i:j+1])
                    else:
                        continue
                    value = self.parse(raw, kind)
                    candidate = field(value, quote, page["page_number"], source)
                    if candidate is not None:
                        candidates[name].append(candidate)
        # Conflicting deterministic candidates are not resolved by first-match.
        return {name: values[0] for name, values in candidates.items()
                if all(v["value"] == values[0]["value"] for v in values)}

    def cell_field(self, row, mapping, name, kind, page_number):
        index = mapping.get(name)
        if index is None or index >= len(row):
            return None
        quote = clean(row[index])
        return field(self.parse(quote, kind), quote, page_number, "tables")

    def table_fields(self, page):
        items, taxes = [], []
        page_number = page["page_number"]
        for table in page.get("tables", []) or []:
            if not table or len(table) < 2:
                continue
            line_map = columns(table[0], LINE_HEADERS)
            tax_map = columns(table[0], TAX_HEADERS)
            if {"description", "quantity", "unit_price", "amount"} <= line_map.keys():
                for row in table[1:]:
                    description = self.cell_field(row, line_map, "description", "text", page_number)
                    if description is None or re.match(r"(?i)^(?:sub\s*total|grand total|total|vat|tax|schedule)\b", description["value"]):
                        continue
                    amount = self.cell_field(row, line_map, "amount", "amount", page_number)
                    if amount is None:
                        continue
                    fields = {"description": description, "amount": amount}
                    for name, kind in (("item_code", "id"), ("quantity", "amount"),
                                       ("unit_price", "amount"), ("discount", "amount"), ("tax_rate", "rate")):
                        fields[name] = self.cell_field(row, line_map, name, kind, page_number)
                    items.append(InvoiceLineItem.model_validate(fields))
            elif set(TAX_HEADERS) <= tax_map.keys():
                for row in table[1:]:
                    fields = {name: self.cell_field(row, tax_map, name,
                                "rate" if name == "tax_rate" else "amount", page_number)
                              for name in TAX_HEADERS}
                    if fields["tax_rate"] is not None and all(fields[k] is not None for k in TAX_HEADERS):
                        taxes.append(TaxBreakdown.model_validate(fields))
        return items, taxes

    def extract(self, page: dict) -> InvoiceData:
        fields = self.scalar_fields(page)
        fields["line_items"], fields["tax_breakdown"] = self.table_fields(page)
        if not fields["line_items"]:
            fields["line_items"] = extract_ocr_items(page, self.normalizer)
        return InvoiceData.model_validate(fields)


def reconcile_invoice(llm: InvoiceData, rules: InvoiceData) -> tuple[InvoiceData, list[HybridIssue]]:
    """Both inputs must already have passed the evidence tracker."""
    data, issues = {}, []
    for name in InvoiceData.model_fields:
        left, right = getattr(llm, name), getattr(rules, name)
        if isinstance(left, list):
            if name == "tax_breakdown":
                filtered = []
                for i, row in enumerate(left):
                    if all(getattr(row, key) is None for key in ("taxable_amount", "tax_amount", "total_amount")):
                        issues.append(HybridIssue(field_path=f"tax_breakdown[{i}]", code="rate_only_tax_row_excluded",
                            message="A rate alone is not an aggregate VAT breakdown.", llm_value=str(row.tax_rate.value)))
                    else:
                        filtered.append(row)
                left = filtered
            if right:
                data[name] = right
                ocr_rows = name == "line_items" and any(
                    item.description.evidence.source != "tables" for item in right
                )
                issues.append(HybridIssue(field_path=name,
                    code="ocr_rows_selected" if ocr_rows else "native_table_selected",
                    message=("Recognized OCR rows selected; OCR values and item codes require review. "
                             "Missing or conflicting currency cells are not repaired. LLM candidates retained in diagnostics."
                             if ocr_rows else "Recognized native table rows selected; LLM candidates retained in diagnostics."),
                    llm_value=str(len(left)), rule_value=str(len(right))))
            else:
                data[name] = left
            continue
        if right is None:
            data[name] = left
        elif left is None:
            data[name] = right
            issues.append(HybridIssue(field_path=name, code="rule_fallback",
                message="Missing LLM field recovered from an explicit source label.", rule_value=str(right.value)))
        elif left.value == right.value:
            data[name] = right
        else:
            data[name] = None
            issues.append(HybridIssue(field_path=name, code="scalar_conflict",
                message="Evidence-supported LLM and rule values disagree; field withheld.",
                llm_value=str(left.value), rule_value=str(right.value)))
    return InvoiceData.model_validate(data), issues
