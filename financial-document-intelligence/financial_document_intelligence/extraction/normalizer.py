import re
from datetime import date
from decimal import Decimal

from financial_document_intelligence.extraction.financial_entity_extractor import FinancialEntityExtractor


class Normalizer:
    def __init__(
        self,
        day_first: bool = True,
        dollar_currency: str | None = None
    ):
        self.parser = FinancialEntityExtractor(
            day_first=day_first,
            dollar_currency=dollar_currency
        )

    def normalize_date(self, value: str) -> date | None:
        parsed = self.parser.parse_date(value)

        if parsed is None:
            return None

        return date.fromisoformat(parsed)

    def normalize_amount(
        self,
        value: str
    ) -> Decimal | None:
        return self.parser.parse_amount(value)

    def normalize_currency(
        self,
        value: str
    ) -> str | None:
        value = value.strip().upper()

        if re.fullmatch(self.parser.CURRENCIES, value):
            return value

        symbols = {
            "€": "EUR",
            "£": "GBP",
            "₹": "INR"
        }

        if value == "$":
            return self.parser.dollar_currency

        return symbols.get(value)

    def normalize_date_from_evidence(
        self,
        quote: str
    ) -> date | None:
        matches = self.parser.DATE_RE.findall(quote)

        if len(matches) != 1:
            return None

        return self.normalize_date(matches[0])

    def normalize_amount_from_evidence(
        self,
        quote: str
    ) -> Decimal | None:
        # Avoid interpreting percentages as money.
        if "%" in quote:
            return None

        matches = self.parser.MONEY_RE.findall(quote)

        if len(matches) != 1:
            return None

        return self.normalize_amount(matches[0])
