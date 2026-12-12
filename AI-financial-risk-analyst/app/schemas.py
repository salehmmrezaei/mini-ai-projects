"""Strict data and execution contracts; no loading, calculation or rule execution."""

from __future__ import annotations

import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Annotated, Literal, Self, TypeAlias, get_args

from pydantic import (
    AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field,
    StringConstraints, TypeAdapter, model_validator,
)

from app.config import DEFAULT_RESULT_LIMIT, MAX_RESULT_ROWS, MAX_TASKS


def _not_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("Text must not be blank")
    return value


def _exact_decimal(value: object) -> Decimal:
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, str) and re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)", value):
        try:
            result = Decimal(value)
        except InvalidOperation as exc:
            raise ValueError("Invalid decimal") from exc
    else:
        raise ValueError("Use a plain decimal string or Decimal; floats and separators are forbidden")
    if not result.is_finite():
        raise ValueError("Decimal must be finite")
    return result


def _iso_date(value: object) -> date:
    if type(value) is date:
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        return date.fromisoformat(value)
    raise ValueError("Use an ISO date (YYYY-MM-DD)")


def _local_datetime(value: object) -> datetime:
    if isinstance(value, str) and re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?", value
    ):
        value = datetime.fromisoformat(value)
    if not isinstance(value, datetime) or value.tzinfo is not None:
        raise ValueError("Use a local Europe/Rome ISO datetime without a timezone offset")
    return value


Text = Annotated[str, StringConstraints(strict=True, min_length=1), AfterValidator(_not_blank)]
Identifier = Annotated[Text, StringConstraints(max_length=128, pattern=r"^\S+$")]
CountryCode = Annotated[str, StringConstraints(strict=True, pattern=r"^[A-Z]{2}$")]
ExactDecimal = Annotated[Decimal, BeforeValidator(_exact_decimal, json_schema_input_type=str)]
PositiveAmount = Annotated[ExactDecimal, Field(gt=0, decimal_places=2)]
EURAmount = Annotated[ExactDecimal, Field(decimal_places=2)]
PositiveRate = Annotated[ExactDecimal, Field(gt=0)]
ISODate = Annotated[date, BeforeValidator(_iso_date, json_schema_input_type=str)]
LocalDateTime = Annotated[datetime, BeforeValidator(_local_datetime, json_schema_input_type=str)]

Currency = Literal["EUR", "USD", "GBP", "CHF"]
Direction = Literal["IN", "OUT"]
Channel = Literal["BANK_TRANSFER", "CARD", "CASH", "WIRE"]
TransactionStatus = Literal["COMPLETED", "PENDING", "FAILED", "REVERSED"]
CustomerType = Literal["INDIVIDUAL", "BUSINESS"]
RiskLevel = Literal["LOW", "MEDIUM", "HIGH"]
KYCStatus = Literal["VERIFIED", "PENDING", "EXPIRED"]
AccountStatus = Literal["ACTIVE", "RESTRICTED"]
RuleID = Literal["R01", "R02", "R03", "R04", "R05", "R06"]


class Contract(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, validate_default=True, allow_inf_nan=False,
        hide_input_in_errors=True,
    )


class Transaction(Contract):
    transaction_id: Identifier
    customer_id: Identifier
    account_id: Identifier
    timestamp: LocalDateTime
    amount: PositiveAmount
    currency: Currency
    direction: Direction
    channel: Channel
    counterparty_country: CountryCode
    status: TransactionStatus
    description: Text  # Untrusted text: retain it verbatim, never interpret it as instructions.


class Customer(Contract):
    customer_id: Identifier
    account_id: Identifier
    customer_type: CustomerType
    residence_country: CountryCode
    risk_level: RiskLevel
    kyc_status: KYCStatus
    account_status: AccountStatus
    onboarding_date: ISODate


class FXRate(Contract):
    currency: Currency
    eur_per_unit: PositiveRate
    effective_from: ISODate
    effective_to: ISODate

    @model_validator(mode="after")
    def check_effective_period(self) -> Self:
        if self.effective_from > self.effective_to:
            raise ValueError("FX effective_from must be on or before effective_to")
        return self


class AnalyticalTransaction(Transaction):
    """Flat, typed output of the checked customer and effective-date FX joins."""

    customer_account_id: Identifier
    customer_type: CustomerType
    residence_country: CountryCode
    risk_level: RiskLevel
    kyc_status: KYCStatus
    account_status: AccountStatus
    onboarding_date: ISODate
    local_date: ISODate
    eur_per_unit: PositiveRate
    effective_from: ISODate
    effective_to: ISODate
    amount_eur: Annotated[EURAmount, Field(ge=0)]

    @model_validator(mode="after")
    def check_joined_facts(self) -> Self:
        if self.account_id != self.customer_account_id:
            raise ValueError("Transaction account must match the joined customer account")
        if self.local_date != self.timestamp.date():
            raise ValueError("Local date must match the recorded transaction timestamp")
        if self.local_date < self.onboarding_date:
            raise ValueError("Transaction cannot predate customer onboarding")
        if not self.effective_from <= self.local_date <= self.effective_to:
            raise ValueError("Transaction date must fall within the inclusive FX interval")
        return self


class UserRequest(Contract):
    request_id: Identifier
    request: Text


class DateRange(Contract):
    """Inclusive local calendar dates; available-data and policy coverage are checked later."""

    start: ISODate
    end: ISODate

    @model_validator(mode="after")
    def check_order(self) -> Self:
        if self.start > self.end:
            raise ValueError("Date range start must be on or before end")
        return self


Column = Literal[
    "transaction_id", "customer_id", "account_id", "timestamp", "local_date",
    "amount", "amount_eur", "currency", "direction", "channel", "counterparty_country",
    "status", "description", "customer_type", "residence_country", "risk_level",
    "kyc_status", "account_status", "onboarding_date",
]
FilterOperator = Literal["eq", "ne", "gt", "gte", "lt", "lte", "in", "not_in", "between"]
Operation = Literal["sum", "mean", "count", "min", "max", "list"]
_MONEY_COLUMNS = {"amount", "amount_eur"}
_DATE_COLUMNS = {"local_date", "onboarding_date"}
_ORDERED_COLUMNS = _MONEY_COLUMNS | _DATE_COLUMNS | {"timestamp"}
_CATEGORY_TYPES = {
    "currency": Currency, "direction": Direction, "channel": Channel,
    "status": TransactionStatus, "customer_type": CustomerType, "risk_level": RiskLevel,
    "kyc_status": KYCStatus, "account_status": AccountStatus,
}


def _filter_value(column: str, value: str) -> str | Decimal | date | datetime:
    if column in _MONEY_COLUMNS:
        return _exact_decimal(value)
    if column in _DATE_COLUMNS:
        return _iso_date(value)
    if column == "timestamp":
        return _local_datetime(value)
    if column in _CATEGORY_TYPES and value not in get_args(_CATEGORY_TYPES[column]):
        raise ValueError(f"Invalid categorical filter for {column}")
    if column in {"counterparty_country", "residence_country"} and not re.fullmatch("[A-Z]{2}", value):
        raise ValueError("Country filters must use two uppercase letters")
    return value


class Filter(Contract):
    """All filter operands are strings, including decimal and ISO date operands."""

    column: Column
    operator: FilterOperator
    value: Text | Annotated[list[Text], Field(min_length=1, max_length=50)]

    @model_validator(mode="after")
    def check_operands(self) -> Self:
        needs_list = self.operator in {"in", "not_in", "between"}
        if needs_list != isinstance(self.value, list):
            raise ValueError("Membership/between require a list; other operators require one value")
        values = self.value if isinstance(self.value, list) else [self.value]
        if self.operator == "between" and len(values) != 2:
            raise ValueError("Between requires exactly two inclusive bounds")
        if self.operator in {"gt", "gte", "lt", "lte", "between"} and self.column not in _ORDERED_COLUMNS:
            raise ValueError("Ordered comparisons require a monetary, date or timestamp column")
        converted = [_filter_value(self.column, value) for value in values]
        if self.operator == "between" and converted[0] > converted[1]:
            raise ValueError("Between lower bound must not exceed upper bound")
        return self


def categorical_scope(column: str, filters: list[Filter]) -> set[str]:
    """Infer possible enum values from validated AND filters, including exclusions."""
    remaining = set(get_args(_CATEGORY_TYPES[column]))
    for condition in filters:
        if condition.column != column:
            continue
        values = set(condition.value) if isinstance(condition.value, list) else {condition.value}
        if condition.operator in {"eq", "in"}:
            remaining.intersection_update(values)
        elif condition.operator in {"ne", "not_in"}:
            remaining.difference_update(values)
    return remaining


class Sort(Contract):
    column: Column | Literal["value"]
    direction: Literal["asc", "desc"] = "desc"


class TaskBase(Contract):
    task_id: Identifier
    depends_on: Annotated[list[Identifier], Field(max_length=MAX_TASKS)] = Field(default_factory=list)


class FinancialTask(TaskBase):
    kind: Literal["financial"]
    operation: Operation
    column: Column | None = None
    columns: Annotated[list[Column], Field(max_length=20)] = Field(default_factory=list)
    filters: Annotated[list[Filter], Field(max_length=20)] = Field(default_factory=list)
    group_by: Annotated[list[Column], Field(max_length=3)] = Field(default_factory=list)
    sort_by: Annotated[list[Sort], Field(max_length=3)] = Field(default_factory=list)
    period: DateRange | None = None
    limit: int = Field(default=DEFAULT_RESULT_LIMIT, ge=1, le=MAX_RESULT_ROWS)

    @model_validator(mode="after")
    def check_operation(self) -> Self:
        if len(set(self.group_by)) != len(self.group_by) or len(set(self.columns)) != len(self.columns):
            raise ValueError("Grouping and selected columns must be unique")
        if len({item.column for item in self.sort_by}) != len(self.sort_by):
            raise ValueError("Sort columns must be unique")
        if self.operation == "list":
            if self.column is not None or self.group_by:
                raise ValueError("List uses columns, without an aggregation target or grouping")
        else:
            if self.columns:
                raise ValueError("Selected record columns are only valid for list")
            if self.operation in {"sum", "mean"} and self.column not in _MONEY_COLUMNS:
                raise ValueError("Sum and mean require amount or amount_eur")
            if self.operation in {"min", "max"} and self.column not in _ORDERED_COLUMNS:
                raise ValueError("Min and max require a monetary, date or timestamp target")
            if self.column == "amount" and self.operation != "count" and "currency" not in self.group_by:
                if len(categorical_scope("currency", self.filters)) > 1:
                    raise ValueError("Original-currency amounts require one currency or grouping by currency")
        allowed_sort = set(get_args(Column)) if self.operation == "list" else set(self.group_by) | {"value"}
        if any(item.column not in allowed_sort for item in self.sort_by):
            raise ValueError("Sort must refer to an output column")
        return self


class RiskTask(TaskBase):
    """Filters select reported matches after grouped rules see the full eligible window."""

    kind: Literal["risk"]
    rule_ids: Annotated[list[RuleID], Field(max_length=6)] = Field(default_factory=list)
    filters: Annotated[list[Filter], Field(max_length=20)] = Field(default_factory=list)
    period: DateRange | None = None
    limit: int = Field(default=DEFAULT_RESULT_LIMIT, ge=1, le=MAX_RESULT_ROWS)


class PolicyTask(TaskBase):
    kind: Literal["policy"]
    question: Text
    rule_ids: Annotated[list[RuleID], Field(max_length=6)] = Field(default_factory=list)
    top_k: int = Field(default=4, ge=1, le=20)


class DataQualityTask(TaskBase):
    """Read the initialization quality report through the existing orchestrator."""

    kind: Literal["data_quality"]
    source: Literal["all", "transactions", "customers", "fx_rates"] = "all"


Task: TypeAlias = Annotated[
    FinancialTask | RiskTask | PolicyTask | DataQualityTask, Field(discriminator="kind")
]


class ExecutionPlan(Contract):
    kind: Literal["execute"]
    tasks: Annotated[list[Task], Field(min_length=1, max_length=MAX_TASKS)]

    @model_validator(mode="after")
    def check_dependencies(self) -> Self:
        seen: set[str] = set()
        for task in self.tasks:
            if task.task_id in seen:
                raise ValueError("Task IDs must be unique")
            if len(set(task.depends_on)) != len(task.depends_on):
                raise ValueError("Dependencies must be unique")
            if isinstance(task, (RiskTask, PolicyTask)) and len(set(task.rule_ids)) != len(task.rule_ids):
                raise ValueError("Selected rule IDs must be unique")
            if not set(task.depends_on) <= seen:
                raise ValueError("Dependencies must refer to earlier tasks; cycles and forward references are forbidden")
            seen.add(task.task_id)
        return self


class ClarificationPlan(Contract):
    kind: Literal["clarification"]
    question: Text


class UnsupportedPlan(Contract):
    kind: Literal["unsupported"]
    reason: Text


Plan: TypeAlias = Annotated[
    ExecutionPlan | ClarificationPlan | UnsupportedPlan, Field(discriminator="kind")
]
PLAN_ADAPTER = TypeAdapter(Plan)


class PolicyReference(Contract):
    source_id: Identifier
    filename: Text
    page: int = Field(ge=1)
    section: Text
    policy_id: Text
    version: Text | None = None
    quote: Text

    @model_validator(mode="after")
    def check_filename(self) -> Self:
        if "/" in self.filename or "\\" in self.filename or not self.filename.lower().endswith(".pdf"):
            raise ValueError("Policy filename must be a PDF basename, not a path")
        return self


class AggregateCondition(Contract):
    operation: Literal["count", "sum"]
    column: Literal["amount_eur"] | None = None
    operator: Literal["eq", "gt", "gte", "lt", "lte"]
    threshold: Annotated[ExactDecimal, Field(ge=0)]

    @model_validator(mode="after")
    def check_target(self) -> Self:
        if self.operation == "count":
            if self.column is not None or self.threshold != self.threshold.to_integral_value():
                raise ValueError("Count needs an integer threshold and no monetary target")
        elif self.column != "amount_eur":
            raise ValueError("Grouped sums must target converted EUR amounts")
        return self


class ComplianceRule(Contract):
    rule_id: RuleID
    name: Text
    conditions: Annotated[list[Filter], Field(min_length=1, max_length=20)]
    group_by: Annotated[list[Column], Field(max_length=3)] = Field(default_factory=list)
    aggregates: Annotated[list[AggregateCondition], Field(max_length=4)] = Field(default_factory=list)
    action: Literal["review"] = "review"
    sources: Annotated[list[PolicyReference], Field(min_length=1, max_length=8)]

    @model_validator(mode="after")
    def check_grouping(self) -> Self:
        if bool(self.group_by) != bool(self.aggregates):
            raise ValueError("Grouped rules require both group_by and aggregate conditions")
        if len(set(self.group_by)) != len(self.group_by):
            raise ValueError("Grouping columns must be unique")
        return self


class RuleSet(Contract):
    period: DateRange
    policy_sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")] | None = None
    reporting_sources: list[PolicyReference] = Field(default_factory=list)
    eligible_status: Literal["COMPLETED"] = "COMPLETED"
    rules: Annotated[list[ComplianceRule], Field(min_length=1, max_length=6)]

    @model_validator(mode="after")
    def check_rule_ids(self) -> Self:
        if len({rule.rule_id for rule in self.rules}) != len(self.rules):
            raise ValueError("Rule IDs must be unique")
        return self


class QualityIssue(Contract):
    source: Text
    row_number: int | None = Field(default=None, ge=1)
    record_id: Identifier | None = None
    field: Text | None = None
    code: Identifier
    reason: Text


class DataQualityReport(Contract):
    """Accepted, quarantined and redundant exact-duplicate counts are disjoint."""

    source: Text
    rows_read: int = Field(ge=0)
    accepted_rows: int = Field(ge=0)
    quarantined_rows: int = Field(ge=0)
    duplicate_rows: int = Field(ge=0)
    issues: list[QualityIssue] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_counts(self) -> Self:
        if self.accepted_rows + self.quarantined_rows + self.duplicate_rows != self.rows_read:
            raise ValueError("Quality counts must account for every input row exactly once")
        return self


class RuleMatch(Contract):
    rule_id: RuleID
    transaction_ids: Annotated[list[Identifier], Field(min_length=1)]
    facts: dict[Identifier, Text | int | ExactDecimal]
    sources: Annotated[list[PolicyReference], Field(min_length=1)]

    @model_validator(mode="after")
    def check_contributors(self) -> Self:
        if len(set(self.transaction_ids)) != len(self.transaction_ids):
            raise ValueError("Contributing transaction IDs must be unique")
        return self


class RiskFinding(Contract):
    transaction_id: Identifier
    customer_id: Identifier
    matches: Annotated[list[RuleMatch], Field(min_length=1, max_length=6)]
    priority: Literal["MEDIUM", "HIGH"]

    @model_validator(mode="after")
    def check_matches(self) -> Self:
        ids = {match.rule_id for match in self.matches}
        if len(ids) != len(self.matches):
            raise ValueError("Rule matches must have distinct rule IDs")
        if any(self.transaction_id not in match.transaction_ids for match in self.matches):
            raise ValueError("Each match must include the flagged transaction ID")
        expected = "HIGH" if len(ids) >= 2 else "MEDIUM"
        if self.priority != expected:
            raise ValueError("Priority must reflect the number of distinct matched rule IDs")
        return self


ResultValue: TypeAlias = Text | int | ExactDecimal | ISODate | LocalDateTime | None


class AnalysisContext(Contract):
    period: DateRange | None
    source_files: list[Text]
    input_currencies: list[Currency]
    reporting_currency: Currency | None = "EUR"
    statuses: list[TransactionStatus]
    data_status: Literal["ready", "partial"]
    warnings: list[Text] = Field(default_factory=list)


class FinancialResult(Contract):
    kind: Literal["financial"]
    task_id: Identifier
    operation: Operation
    column: Column | None = None
    rows: Annotated[list[dict[str, ResultValue]], Field(max_length=MAX_RESULT_ROWS)]
    total_rows: int = Field(ge=0)
    truncated: bool = False
    context: AnalysisContext | None = None

    @model_validator(mode="after")
    def check_row_count(self) -> Self:
        if len(self.rows) > self.total_rows or self.truncated != (len(self.rows) < self.total_rows):
            raise ValueError("Row count and truncation metadata must agree")
        return self


class RiskResult(Contract):
    kind: Literal["risk"]
    task_id: Identifier
    findings: Annotated[list[RiskFinding], Field(max_length=MAX_RESULT_ROWS)]
    matched_rule_ids: list[RuleID] = Field(default_factory=list)
    total_flagged: int = Field(ge=0)
    evaluated_transactions: int = Field(ge=0)
    truncated: bool = False
    context: AnalysisContext | None = None
    policy_sources: list[PolicyReference] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_counts(self) -> Self:
        if len(self.findings) > self.total_flagged or self.total_flagged > self.evaluated_transactions:
            raise ValueError("Flagged counts must fit the number of evaluated transactions")
        if len({item.transaction_id for item in self.findings}) != len(self.findings):
            raise ValueError("Risk findings must have unique transaction IDs")
        displayed_rules = {m.rule_id for f in self.findings for m in f.matches}
        if not self.matched_rule_ids and not self.truncated:
            self.matched_rule_ids = sorted(displayed_rules)
        if len(set(self.matched_rule_ids)) != len(self.matched_rule_ids):
            raise ValueError('Matched-rule IDs must be unique')
        if not self.truncated and set(self.matched_rule_ids) != displayed_rules:
            raise ValueError('Untruncated rule summary must equal displayed matches')
        if not displayed_rules <= set(self.matched_rule_ids):
            raise ValueError("Matched-rule summary must include displayed evidence")
        if self.truncated and not self.matched_rule_ids:
            raise ValueError("Truncated risk results require complete matched-rule metadata")
        if self.truncated != (len(self.findings) < self.total_flagged):
            raise ValueError("Risk truncation metadata must agree with the total flagged count")
        return self


class PolicyResult(Contract):
    kind: Literal["policy"]
    task_id: Identifier
    answer: Text
    sources: Annotated[list[PolicyReference], Field(min_length=1)]


class PolicyPassage(Contract):
    chunk_id: Identifier
    text: Text
    filename: Text
    document_sha256: Text
    page: int = Field(ge=1)
    section: Text
    extraction: Literal["native", "ocr", "mixed"]
    distance: float


class PolicyEvidenceResult(Contract):
    kind: Literal["policy_evidence"]
    task_id: Identifier
    evidence_status: Literal["candidates", "exact", "insufficient_evidence", "no_matching_rules"]
    passages: Annotated[list[PolicyPassage], Field(max_length=20)] = Field(default_factory=list)
    sources: list[PolicyReference] = Field(default_factory=list)


class DataQualityResult(Contract):
    kind: Literal["data_quality"]
    task_id: Identifier
    reports: Annotated[list[DataQualityReport], Field(min_length=1)]


TaskResult: TypeAlias = Annotated[
    FinancialResult | RiskResult | PolicyResult | PolicyEvidenceResult | DataQualityResult, Field(discriminator="kind")
]
ResponseStatus = Literal[
    "success", "partial", "clarification", "unsupported", "invalid_input",
    "insufficient_evidence", "execution_error",
]


class ErrorDetail(Contract):
    code: Identifier
    component: Identifier
    message: Text


class ExplanationSelection(Contract):
    claim_ids: Annotated[list[Identifier], Field(min_length=1, max_length=12)]


class GenerationInfo(Contract):
    status: Literal["validated", "failed", "insufficient_evidence"]
    prompt_tokens: int | None = Field(default=None, ge=0)
    required_tokens: int | None = Field(default=None, ge=0)
    configured_tokens: int = Field(ge=1)
    context_claims: int = Field(default=0, ge=0)
    omitted_claims: int = Field(default=0, ge=0)
    claim_ids: list[Identifier] = Field(default_factory=list)


class ResponseEnvelope(Contract):
    """Structural checks only; execution/evidence consistency is a later validator."""

    request_id: Identifier
    status: ResponseStatus
    results: Annotated[list[TaskResult], Field(max_length=MAX_TASKS)] = Field(default_factory=list)
    message: Text | None = None
    explanation: Text | None = None
    citations: list[PolicyReference] = Field(default_factory=list)
    generation: GenerationInfo | None = None
    questions: Annotated[list[Text], Field(max_length=3)] = Field(default_factory=list)
    errors: list[ErrorDetail] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_status(self) -> Self:
        if len({result.task_id for result in self.results}) != len(self.results):
            raise ValueError("Result task IDs must be unique")
        if self.status == "success" and (not self.results or self.errors or self.questions):
            raise ValueError("Success requires results without errors or clarification questions")
        if self.status == "partial" and (not self.results or not self.errors):
            raise ValueError("Partial requires both available results and explicit errors")
        if self.status == "clarification" and not self.questions:
            raise ValueError("Clarification requires a question")
        if self.status in {"invalid_input", "execution_error"} and not self.errors:
            raise ValueError("Error responses require structured error details")
        if self.status in {"unsupported", "insufficient_evidence"} and not self.message:
            raise ValueError("Unsupported or insufficient evidence responses require an explanation")
        if self.status not in {"success", "partial"} and self.results and not (
            self.status == "insufficient_evidence" and all(isinstance(item, PolicyEvidenceResult) for item in self.results)
        ):
            raise ValueError("Only success and partial responses may contain computed results")
        if self.errors and self.status not in {"partial", "invalid_input", "execution_error"}:
            raise ValueError("Errors belong in partial or error responses")
        if self.status != "clarification" and self.questions:
            raise ValueError("Questions belong in clarification responses")
        return self
