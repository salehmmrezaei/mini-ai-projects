
from typing import Literal

from pydantic import BaseModel, Field

from financial_document_intelligence.schemas import (
    DOCUMENT_SCHEMAS,
    ExtractedField,
    InvoiceData
)

from financial_document_intelligence.llm.llm_entity_extractor import FinancialData


class MergeIssue(BaseModel):

    field_path: str

    code: Literal[
        "scalar_conflict",
        "repeated_item_code"
    ]

    message: str

    page_numbers: list[int] = Field(
        default_factory=list
    )

    values: list[str] = Field(
        default_factory=list
    )


class DocumentMerger:

    def merge_scalar_fields(
        self,
        field_name: str,
        candidates: list[ExtractedField]
    ) -> tuple[
        ExtractedField | None,
        MergeIssue | None
    ]:

        if not candidates:
            return None, None

        unique_candidates = []

        for candidate in candidates:

            already_exists = any(
                candidate.value == existing.value
                for existing in unique_candidates
            )

            if not already_exists:
                unique_candidates.append(candidate)

        # All available values agree.

        if len(unique_candidates) == 1:

            return unique_candidates[0], None

        # Different supported values were extracted.

        issue = MergeIssue(
            field_path=field_name,
            code="scalar_conflict",
            message=(
                f"Conflicting values were extracted "
                f"for '{field_name}'."
            ),
            page_numbers=sorted({
                candidate.evidence.page_number
                for candidate in candidates
            }),
            values=[
                str(candidate.value)
                for candidate in unique_candidates
            ]
        )

        return None, issue

    def detect_repeated_item_codes(
        self,
        invoice: InvoiceData
    ) -> list[MergeIssue]:

        items_by_code = {}

        for item in invoice.line_items:

            if item.item_code is None:
                continue

            code = (
                item.item_code.value
                .strip()
                .casefold()
            )

            items_by_code.setdefault(
                code,
                []
            ).append(item)

        issues = []

        for code, items in items_by_code.items():

            if len(items) <= 1:
                continue

            issues.append(
                MergeIssue(
                    field_path="line_items",
                    code="repeated_item_code",
                    message=(
                        f"Item code '{code}' appears "
                        f"{len(items)} times. "
                        "Manual reconciliation may "
                        "be necessary."
                    ),
                    page_numbers=sorted({
                        item.item_code.evidence.page_number
                        for item in items
                    }),
                    values=[
                        item.item_code.value
                        for item in items
                    ]
                )
            )

        return issues

    def merge(
        self,
        page_data: list[FinancialData],
        document_type: str
    ) -> tuple[
        FinancialData | None,
        list[MergeIssue]
    ]:

        schema = DOCUMENT_SCHEMAS.get(
            document_type
        )

        if schema is None:

            raise ValueError(
                f"Unsupported document type: "
                f"{document_type}"
            )

        if not page_data:
            return None, []

        for document in page_data:

            if not isinstance(document, schema):

                raise TypeError(
                    "Page data does not match the "
                    "selected document schema."
                )

        merged_data = {}

        issues = []

        for field_name in schema.model_fields:

            values = [
                getattr(document, field_name)
                for document in page_data
            ]

            # Collection fields:
            # line items, deductions, tax breakdowns,
            # financial metrics.

            if isinstance(values[0], list):

                merged_data[field_name] = [
                    item
                    for collection in values
                    for item in collection
                ]

                continue

            # Scalar fields.

            candidates = [
                value
                for value in values
                if value is not None
            ]

            merged_value, issue = (
                self.merge_scalar_fields(
                    field_name,
                    candidates
                )
            )

            merged_data[field_name] = merged_value

            if issue is not None:
                issues.append(issue)

        result = schema.model_validate(
            merged_data
        )

        if isinstance(result, InvoiceData):

            issues.extend(
                self.detect_repeated_item_codes(
                    result
                )
            )

        return result, issues
