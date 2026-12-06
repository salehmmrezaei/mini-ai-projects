from datetime import date
from decimal import Decimal
from typing import Generic, Literal, TypeVar, Annotated

from pydantic import BaseModel, ConfigDict, Field


T = TypeVar("T")

CurrencyCode = Annotated[
    str,
    Field(pattern=r"^[A-Z]{3}$")
]

NonEmptyString = Annotated[
    str,
    Field(min_length=1)
]


class BaseSchema(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )


class Evidence(BaseSchema):
    page_number: int = Field(ge=1)
    source: Literal[
        "text",
        "ocr_text",
        "native_text",
        "tables"
    ]
    quote: NonEmptyString


class ExtractedField(BaseSchema, Generic[T]):
    value: T
    evidence: Evidence


class InvoiceLineItem(BaseSchema):
    item_code: ExtractedField[str] | None = None
    description: ExtractedField[str]
    quantity: ExtractedField[Decimal] | None = None
    unit_price: ExtractedField[Decimal] | None = None
    discount: ExtractedField[Decimal] | None = None
    tax_rate: ExtractedField[Decimal] | None = None
    amount: ExtractedField[Decimal] | None = None


class InvoiceData(BaseSchema):
    invoice_number: ExtractedField[str] | None = None
    invoice_date: ExtractedField[date] | None = None
    due_date: ExtractedField[date] | None = None
    supplier: ExtractedField[str] | None = None
    customer: ExtractedField[str] | None = None
    currency: ExtractedField[CurrencyCode] | None = None
    subtotal: ExtractedField[Decimal] | None = None
    tax_rate: ExtractedField[Decimal] | None = None
    tax_amount: ExtractedField[Decimal] | None = None
    total_amount: ExtractedField[Decimal] | None = None
    amount_due: ExtractedField[Decimal] | None = None
    line_items: list[InvoiceLineItem] = Field(
        default_factory=list
    )
    subtotal_before_discounts: ExtractedField[Decimal] | None = None
    total_discount: ExtractedField[Decimal] | None = None
    amount_paid: ExtractedField[Decimal] | None = None
    tax_breakdown: list[TaxBreakdown] = Field(
        default_factory=list
    )


class PayslipDeduction(BaseSchema):
    description: ExtractedField[str]
    amount: ExtractedField[Decimal]


class PayslipData(BaseSchema):
    employee_name: ExtractedField[str] | None = None
    employee_id: ExtractedField[str] | None = None
    employer_name: ExtractedField[str] | None = None
    salary_period: ExtractedField[str] | None = None
    period_start: ExtractedField[date] | None = None
    period_end: ExtractedField[date] | None = None
    payment_date: ExtractedField[date] | None = None
    currency: ExtractedField[CurrencyCode] | None = None
    gross_salary: ExtractedField[Decimal] | None = None
    total_deductions: ExtractedField[Decimal] | None = None
    net_salary: ExtractedField[Decimal] | None = None
    deductions: list[PayslipDeduction] = Field(
        default_factory=list
    )


class FinancialMetric(BaseSchema):
    name: ExtractedField[str]
    value: ExtractedField[Decimal]
    unit: ExtractedField[str] | None = None
    reporting_period: ExtractedField[str] | None = None


class FinancialReportData(BaseSchema):
    organization: ExtractedField[str] | None = None
    report_title: ExtractedField[str] | None = None
    reporting_period: ExtractedField[str] | None = None
    period_start: ExtractedField[date] | None = None
    period_end: ExtractedField[date] | None = None
    currency: ExtractedField[CurrencyCode] | None = None
    metrics: list[FinancialMetric] = Field(
        default_factory=list
    )


class TaxBreakdown(BaseSchema):
    tax_rate: ExtractedField[Decimal]
    taxable_amount: ExtractedField[Decimal] | None = None
    tax_amount: ExtractedField[Decimal] | None = None
    total_amount: ExtractedField[Decimal] | None = None


DOCUMENT_SCHEMAS = {
    "invoice": InvoiceData,
    "payslip": PayslipData,
    "financial_report": FinancialReportData
}
