"""Rule-based extraction for one English-language invoice at a time."""

import re
from datetime import datetime
from decimal import Decimal, InvalidOperation


class FinancialEntityExtractor:
    CURRENCIES = r"EUR|USD|GBP|CAD|AUD|CHF|JPY|INR|NZD|CNY"
    CURRENCY_TOKEN = rf"(?:{CURRENCIES}|[€$£¥₹])"
    NUMBER = r"[0-9]+(?:[., \u00a0\u202f][0-9]+)*"
    MONEY = (
        rf"(?:{CURRENCY_TOKEN}[ \t]*)?{NUMBER}"
        rf"(?:[ \t]*{CURRENCY_TOKEN})?"
    )
    SIGNED_MONEY = rf"(?:[+\-−]?[ \t]*{MONEY}|\([ \t]*{MONEY}[ \t]*\))"
    MONEY_RE = re.compile(rf"{SIGNED_MONEY}", re.IGNORECASE)
    MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    DATE_RE = re.compile(
        rf"(?:\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}[./-]\d{{1,2}}[./-]\d{{4}}|"
        rf"\d{{1,2}}[ \t]+{MONTH}[ \t]+\d{{4}}|"
        rf"{MONTH}[ \t]+\d{{1,2}},?[ \t]+\d{{4}})", re.IGNORECASE
    )
    HEADER_ALIASES = {
        "description": {"description", "item", "product", "service", "item description", "product description"},
        "quantity": {"qty", "quantity", "units"},
        "unit_price": {"unit price", "price per unit", "rate"},
        "amount": {"amount", "line total", "total", "net amount", "line amount"},
    }

    def __init__(self, day_first: bool = True, dollar_currency: str | None = None):
        # English invoices can use either day/month or month/day dates.
        self.day_first = day_first
        # A bare dollar sign does not uniquely identify USD.
        self.dollar_currency = dollar_currency

    @staticmethod
    def _labelled_values(text: str, labels: str) -> list[str]:
        pattern = rf"^[ \t]*(?:{labels})(?=[ \t:#.]|$)[ \t]*[.:#]?[ \t]*([^ \t\r\n.:#][^\r\n]*?)[ \t]*$"
        return [m.group(1).strip() for m in re.finditer(pattern, text, re.I | re.M)]

    def extract_invoice_number(self, text: str) -> str | None:
        pattern = r"\binvoice[ \t]*(?:number\b|no\b\.?|id\b|#)[ \t]*[:#]?[ \t]*([A-Za-z0-9][A-Za-z0-9._/-]*)(?![A-Za-z0-9._/-])"
        match = re.search(pattern, text, re.IGNORECASE)
        return match.group(1).rstrip(".") if match else None

    def parse_date(self, value: str) -> str | None:
        value = value.strip()
        if not self.DATE_RE.fullmatch(value):
            return None
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            formats = ["%Y-%m-%d"]
        elif re.fullmatch(r"\d{1,2}[./-]\d{1,2}[./-]\d{4}", value):
            value = re.sub(r"[./-]", "/", value)
            formats = ["%d/%m/%Y" if self.day_first else "%m/%d/%Y"]
        else:
            value = " ".join(value.replace(",", " ").split())
            formats = ["%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y"]
        for fmt in formats:
            try:
                return datetime.strptime(value, fmt).date().isoformat()
            except ValueError:
                continue
        return None

    def _extract_date(self, text: str, labels: str) -> str | None:
        for value in self._labelled_values(text, labels):
            result = self.parse_date(value)
            if result is not None:
                return result
        return None

    def extract_invoice_date(self, text: str) -> str | None:
        return self._extract_date(text, r"invoice[ \t]+date|date[ \t]+of[ \t]+issue|issue[ \t]+date|date")

    def extract_due_date(self, text: str) -> str | None:
        return self._extract_date(text, r"due[ \t]+date|payment[ \t]+due[ \t]+date|pay[ \t]+by|due")

    def parse_amount(self, value: str) -> Decimal | None:
        """Parse common US/EU money notation, with at most two decimal places."""
        value = value.strip()
        if not self.MONEY_RE.fullmatch(value):
            return None
        negative = value.startswith(("-", "−", "("))
        value = value.strip("()+-− \t")
        value = re.sub(self.CURRENCY_TOKEN, "", value, flags=re.I).strip()
        value = value.replace("\u00a0", " ").replace("\u202f", " ")
        # Decimal separator is the last punctuation if it has 1–2 digits after it.
        # A single separator followed by 3 digits is treated as grouping.
        decimal_sep = None
        if re.search(r"[.,][0-9]{1,2}$", value):
            decimal_sep = value[max(value.rfind("."), value.rfind(","))]
        if decimal_sep:
            integer, fraction = value.rsplit(decimal_sep, 1)
            if decimal_sep in integer:
                return None
        else:
            integer, fraction = value, None
        # Require consistent thousands grouping, rather than silently deleting punctuation.
        if re.fullmatch(r"[0-9]+", integer):
            digits = integer
        elif re.fullmatch(r"[0-9]{1,3}(?P<sep>[., ])[0-9]{3}(?:(?P=sep)[0-9]{3})*", integer):
            digits = re.sub(r"[., ]", "", integer)
        else:
            return None
        try:
            amount = Decimal(digits + ("." + fraction if fraction is not None else ""))
            return -amount if negative else amount
        except InvalidOperation:
            return None

    def _extract_amount(self, text: str, labels: str) -> Decimal | None:
        for value in self._labelled_values(text, labels):
            amount = self.parse_amount(value)
            if amount is not None:
                return amount
        return None

    def extract_subtotal(self, text: str) -> Decimal | None:
        return self._extract_amount(text, r"sub[ -]?total|net[ \t]+total|total[ \t]+before[ \t]+tax")

    def extract_tax_amount(self, text: str) -> Decimal | None:
        return self._extract_amount(text, r"(?:total[ \t]+)?(?:vat|tax|gst|sales[ \t]+tax)(?:[ \t]+amount)?(?:[ \t]*\(?[0-9]+(?:[.,][0-9]+)?[ \t]*%\)?)?")

    def extract_tax_rate(self, text: str) -> Decimal | None:
        pattern = r"^[ \t]*(?:vat|tax|gst|sales[ \t]+tax)(?:[ \t]+rate)?[ \t]*[:(]?[ \t]*([0-9]+(?:[.,][0-9]+)?)[ \t]*%"
        match = re.search(pattern, text, re.I | re.M)
        return Decimal(match.group(1).replace(",", ".")) if match else None

    def extract_total_amount(self, text: str) -> Decimal | None:
        # Prefer an explicit invoice/grand total; do not treat subtotal or balance due as total.
        for labels in (r"grand[ \t]+total|invoice[ \t]+total|total[ \t]+(?:amount|incl\.?[ \t]+(?:vat|tax))", r"total"):
            amount = self._extract_amount(text, labels)
            if amount is not None:
                return amount
        return None

    def extract_amount_due(self, text: str) -> Decimal | None:
        return self._extract_amount(text, r"amount[ \t]+due|balance[ \t]+due|total[ \t]+due")

    def extract_currency(self, text: str) -> str | None:
        # Prefer an explicit currency label; otherwise require consistent monetary evidence.
        explicit = self._labelled_values(text, r"(?:invoice[ \t]+)?currency")
        for value in explicit:
            if re.fullmatch(self.CURRENCIES, value, re.I):
                return value.upper()
        found = set()
        for match in re.finditer(rf"\b({self.CURRENCIES})\b[ \t]*(?=[0-9])|(?<=[0-9])[ \t]*\b({self.CURRENCIES})\b", text, re.I):
            found.add((match.group(1) or match.group(2)).upper())
        for symbol, code in {"€": "EUR", "£": "GBP", "₹": "INR", "$": self.dollar_currency}.items():
            if code and re.search(rf"{re.escape(symbol)}[ \t]*[0-9]|[0-9][ \t]*{re.escape(symbol)}", text):
                found.add(code)
        return next(iter(found)) if len(found) == 1 else None

    def extract_supplier(self, text: str) -> str | None:
        values = self._labelled_values(text, r"supplier|seller|vendor|issued[ \t]+by|from")
        return next((v for v in values if v), None)

    def extract_customer(self, text: str) -> str | None:
        values = self._labelled_values(text, r"customer|buyer|bill[ \t]+to|billed[ \t]+to|sold[ \t]+to")
        return next((v for v in values if v), None)

    def extract_line_items(self, tables: list) -> list[dict]:
        """Read explicit, first-row headers; skip unrecognized table layouts."""
        items = []
        for table in tables:
            if not table or len(table) < 2:
                continue
            headers = [" ".join((cell or "").lower().split()) for cell in table[0]]
            columns = {}
            for field, aliases in self.HEADER_ALIASES.items():
                matches = [i for i, header in enumerate(headers) if header in aliases]
                if len(matches) == 1:
                    columns[field] = matches[0]
            if "description" not in columns or "amount" not in columns:
                continue
            for row in table[1:]:
                def cell(field: str) -> str:
                    i = columns.get(field)
                    return (row[i] or "").strip() if i is not None and i < len(row) else ""
                description = cell("description")
                amount = self.parse_amount(cell("amount"))
                if not description or amount is None or re.match(r"^(?:sub[ -]?total|grand total|total|tax|vat|gst|amount due)\b", description, re.I):
                    continue
                quantity = self.parse_amount(cell("quantity"))
                unit_price = self.parse_amount(cell("unit_price"))
                items.append({
                    "description": description,
                    "quantity": self._as_string(quantity),
                    "unit_price": self._as_string(unit_price),
                    "amount": self._as_string(amount),
                })
        return items

    @staticmethod
    def _as_string(value: Decimal | None) -> str | None:
        return format(value, "f") if value is not None else None

    def extract_entities(self, text: str) -> dict:
        """Extract scalar fields. Missing values are None; decimals are JSON-safe strings."""
        return {
            "invoice_number": self.extract_invoice_number(text),
            "invoice_date": self.extract_invoice_date(text),
            "due_date": self.extract_due_date(text),
            "currency": self.extract_currency(text),
            "supplier": self.extract_supplier(text),
            "customer": self.extract_customer(text),
            "subtotal": self._as_string(self.extract_subtotal(text)),
            "tax_rate": self._as_string(self.extract_tax_rate(text)),
            "tax_amount": self._as_string(self.extract_tax_amount(text)),
            "total_amount": self._as_string(self.extract_total_amount(text)),
            "amount_due": self._as_string(self.extract_amount_due(text)),
        }

    def process_document(self, pages: list[dict]) -> dict:
        """Consume preprocessed page dictionaries for a single invoice."""
        pages = sorted(pages, key=lambda page: page["page_number"])
        # Primary extraction first; secondary OCR/native text only fills missing fields.
        primary = "\n".join(page.get("cleaned_text", page.get("text", "")) for page in pages)
        entities = self.extract_entities(primary)
        for clean_key, raw_key in (("cleaned_ocr_text", "ocr_text"), ("cleaned_native_text", "native_text")):
            secondary = "\n".join(page.get(clean_key, page.get(raw_key, "")) for page in pages)
            fallback = self.extract_entities(secondary)
            for field, value in fallback.items():
                if entities[field] is None:
                    entities[field] = value
        entities["line_items"] = self.extract_line_items([
            table for page in pages for table in page.get("tables", [])
        ])
        return entities
