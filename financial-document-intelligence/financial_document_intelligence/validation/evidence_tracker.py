
import re
import unicodedata

from datetime import date
from decimal import Decimal
from typing import Iterator, Literal

from pydantic import BaseModel

from financial_document_intelligence.schemas import ExtractedField
from financial_document_intelligence.extraction.normalizer import Normalizer


class EvidenceIssue(BaseModel):

    field_path: str
    page_number: int

    code: Literal[
        "page_not_found",
        "source_not_found",
        "quote_not_found",
        "value_mismatch",
        "value_unverifiable"
    ]

    message: str

    extracted_value: str | None = None
    expected_value: str | None = None


class EvidenceTracker:

    def __init__(
        self,
        normalizer: Normalizer | None = None
    ):
        self.normalizer = (
            normalizer
            if normalizer is not None
            else Normalizer()
        )

    @staticmethod
    def normalize_text(text: str) -> str:
        text = unicodedata.normalize("NFKC", text)
        text = " ".join(text.split())
        return text.casefold()

    def contains_quote(
        self,
        quote: str,
        source: str
    ) -> bool:

        quote = self.normalize_text(quote)
        source = self.normalize_text(source)

        if not quote:
            return False

        pattern = rf"(?<!\w){re.escape(quote)}(?!\w)"

        return re.search(pattern, source) is not None

    def get_source_candidates(
        self,
        page: dict,
        source: str
    ) -> list[str]:

        if source == "tables":

            candidates = []

            for table in page.get("tables", []):

                for row in table:

                    row_text = " ".join(
                        str(cell)
                        for cell in row
                        if cell is not None
                    )

                    if row_text.strip():
                        candidates.append(row_text)

            return candidates

        if source not in {
            "text",
            "ocr_text",
            "native_text"
        }:
            return []

        candidates = []

        for key in (source, f"cleaned_{source}"):

            text = page.get(key)

            if isinstance(text, str) and text.strip():

                if text not in candidates:
                    candidates.append(text)

        return candidates

    def iter_extracted_fields(
        self,
        obj,
        path: str = ""
    ) -> Iterator[tuple[str, ExtractedField]]:

        if isinstance(obj, ExtractedField):

            yield path, obj

            return

        if isinstance(obj, BaseModel):

            for field_name in type(obj).model_fields:

                value = getattr(obj, field_name)

                field_path = (
                    f"{path}.{field_name}"
                    if path
                    else field_name
                )

                yield from self.iter_extracted_fields(
                    value,
                    field_path
                )

        elif isinstance(obj, list):

            for index, item in enumerate(obj):

                yield from self.iter_extracted_fields(
                    item,
                    f"{path}[{index}]"
                )

    def get_value_from_evidence(
        self,
        field_path: str,
        field: ExtractedField
    ):

        value = field.value
        quote = field.evidence.quote

        field_name = field_path.split(".")[-1]

        if isinstance(value, date):

            return (
                self.normalizer
                .normalize_date_from_evidence(quote)
            )

        if isinstance(value, Decimal):

            if field_name == "tax_rate":

                matches = re.findall(
                    r"(?<![\d.,])"
                    r"(\d+(?:[.,]\d+)?)\s*%",
                    quote
                )

                if len(matches) != 1:
                    return None

                return Decimal(
                    matches[0].replace(",", ".")
                )

            return (
                self.normalizer
                .normalize_amount_from_evidence(quote)
            )

        if isinstance(value, str):

            if self.contains_quote(value, quote):
                return value

            if field_name == "currency":

                normalized = (
                    self.normalizer
                    .normalize_currency(quote)
                )

                if normalized is not None:
                    return normalized

                return (
                    self.normalizer.parser
                    .extract_currency(quote)
                )

        return None

    def verify_field(
        self,
        field_path: str,
        field: ExtractedField,
        pages_by_number: dict[int, dict]
    ) -> EvidenceIssue | None:

        evidence = field.evidence

        issue_context = {
            "field_path": field_path,
            "page_number": evidence.page_number,
            "extracted_value": str(field.value)
        }

        # 1. Verify page existence

        page = pages_by_number.get(
            evidence.page_number
        )

        if page is None:

            return EvidenceIssue(
                **issue_context,
                code="page_not_found",
                message="Referenced page does not exist."
            )

        # 2. Verify extraction source

        sources = self.get_source_candidates(
            page,
            evidence.source
        )

        if not sources:

            return EvidenceIssue(
                **issue_context,
                code="source_not_found",
                message=(
                    f"Source '{evidence.source}' "
                    "is unavailable on this page."
                )
            )

        # 3. Verify supporting quote

        quote_found = any(
            self.contains_quote(
                evidence.quote,
                source
            )
            for source in sources
        )

        if not quote_found:

            return EvidenceIssue(
                **issue_context,
                code="quote_not_found",
                message=(
                    "Evidence quote was not found "
                    "in the referenced source."
                )
            )

        # 4. Verify extracted value

        expected_value = self.get_value_from_evidence(
            field_path,
            field
        )

        if expected_value is None:

            return EvidenceIssue(
                **issue_context,
                code="value_unverifiable",
                message=(
                    "The quote exists, but the "
                    "extracted value cannot be "
                    "deterministically verified."
                )
            )

        if expected_value != field.value:

            return EvidenceIssue(
                **issue_context,
                code="value_mismatch",
                message=(
                    "Extracted value does not match "
                    "the normalized source value."
                ),
                expected_value=str(expected_value)
            )

        return None

    def verify_document(
        self,
        financial_data: BaseModel,
        pages: list[dict]
    ) -> list[EvidenceIssue]:

        pages_by_number = {
            page["page_number"]: page
            for page in pages
        }

        issues = []

        for field_path, field in (
            self.iter_extracted_fields(financial_data)
        ):

            issue = self.verify_field(
                field_path,
                field,
                pages_by_number
            )

            if issue is not None:
                issues.append(issue)

        return issues
