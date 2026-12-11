"""Row contracts, identity conflicts, effective periods and relationship validation."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date

import pandas as pd
from pydantic import TypeAdapter, ValidationError

from app.data_processing.loader import LoadedTable, ROW_SCHEMAS, SOURCE_ROW
from app.schemas import (
    AnalyticalTransaction, Currency, DataQualityReport, Identifier, ISODate, QualityIssue,
)

logger = logging.getLogger(__name__)
_IDENTIFIER = TypeAdapter(Identifier)
_DATE = TypeAdapter(ISODate)
_CURRENCY = TypeAdapter(Currency)
_KEYS = {"transactions": ["transaction_id"], "customers": ["customer_id"],
         "fx_rates": ["currency", "effective_from", "effective_to"]}


class DataValidationError(ValueError):
    """An invalid table/derived dataset cannot be used for analysis."""


def row_issue(
    table: LoadedTable, row: int, code: str, reason: str, field: str | None = None,
) -> QualityIssue:
    candidate = table.frame.at[row, _KEYS[table.kind][0]]
    try:
        record_id = _IDENTIFIER.validate_python(candidate.strip() if isinstance(candidate, str) else candidate)
    except ValidationError:
        record_id = None
    return QualityIssue(
        source=str(table.source), row_number=int(row), record_id=record_id,
        field=field, code=code, reason=reason,
    )


@dataclass
class ValidatedTable:
    input: LoadedTable
    frame: pd.DataFrame
    quarantined_rows: set[int]
    duplicate_rows: set[int]
    issues: list[QualityIssue]

    def quarantine(self, rows: Iterable[int], code: str, reason: str, field: str | None = None) -> None:
        selected = set(rows)
        if not selected <= set(self.input.frame.index):
            raise DataValidationError("Quarantine refers to an unknown source row")
        self.issues.extend(row_issue(self.input, row, code, reason, field) for row in sorted(selected))
        self.quarantined_rows.update(selected)
        self.duplicate_rows.difference_update(selected)
        self.frame = self.frame.drop(index=list(selected), errors="ignore")

    def report(self) -> DataQualityReport:
        return DataQualityReport(
            source=str(self.input.source), rows_read=len(self.input.frame), accepted_rows=len(self.frame),
            quarantined_rows=len(self.quarantined_rows), duplicate_rows=len(self.duplicate_rows),
            issues=list(self.issues),
        )


def _validate_identities(result: ValidatedTable) -> None:
    keys = _KEYS[result.input.kind]
    for _, group in result.input.frame.groupby(keys, sort=False, dropna=False):
        if len(group) < 2 or any(not str(group.iloc[0][key]).strip() for key in keys):
            continue
        if len(group.drop_duplicates()) != 1:
            result.quarantine(group.index, "conflicting_duplicate", "Conflicting records share an identity; all copies quarantined", ",".join(keys))
            continue
        original, *copies = list(group.index)
        for row in copies:
            result.issues.append(row_issue(
                result.input, row, "duplicate_id", f"Identical copy of source row {original}; counted once only if valid", ",".join(keys),
            ))
        redundant = set(copies) - result.quarantined_rows
        result.duplicate_rows.update(redundant)
        result.frame = result.frame.drop(index=list(redundant), errors="ignore")
    if result.input.kind == "customers":
        # Inspect the complete input, including invalid profiles: an invalid conflicting
        # record must not let another customer silently claim the same account.
        for account, group in result.input.frame.groupby("account_id", sort=False):
            if account and group.customer_id.nunique() > 1:
                result.quarantine(group.index, "duplicate_account", "Account is assigned to multiple customer IDs; all profiles quarantined", "account_id")


def _validate_fx_overlaps(result: ValidatedTable) -> None:
    intervals: dict[str, list[tuple[int, date, date]]] = {}
    # Parse dates independently of rate validity so an invalid overlapping rate cannot
    # make a competing rate appear unambiguous.
    for row, record in result.input.frame.to_dict(orient="index").items():
        try:
            currency = _CURRENCY.validate_python(record["currency"])
            start = _DATE.validate_python(record["effective_from"])
            end = _DATE.validate_python(record["effective_to"])
        except ValidationError:
            continue
        if start <= end:
            intervals.setdefault(currency, []).append((row, start, end))
    for items in intervals.values():
        items.sort(key=lambda item: item[1])
        conflicts: set[int] = set()
        for position, (row, start, end) in enumerate(items):
            for other, next_start, _ in items[position + 1:]:
                if next_start > end:
                    break
                if not result.input.frame.loc[row].equals(result.input.frame.loc[other]):
                    conflicts.update((row, other))
        if conflicts:
            result.quarantine(conflicts, "overlapping_fx", "Inclusive FX intervals overlap; competing rate records quarantined", "effective_from,effective_to")


def validate_table(table: LoadedTable, issues: Sequence[QualityIssue] = ()) -> ValidatedTable:
    """Validate all rows before discarding duplicates; never select a valid-looking twin."""
    schema = ROW_SCHEMAS[table.kind]
    if set(table.frame.columns) != set(schema.model_fields) or not table.frame.index.is_unique:
        raise DataValidationError("Loaded table has invalid columns or nonunique source row numbers")
    typed: dict[int, dict[str, object]] = {}
    rejected: set[int] = set()
    found = list(issues)
    for row, record in table.frame.to_dict(orient="index").items():
        try:
            typed[row] = schema.model_validate(record).model_dump()
        except ValidationError as exc:
            rejected.add(row)
            for error in exc.errors(include_input=False, include_url=False):
                field = str(error["loc"][0]) if error["loc"] else None
                value = record.get(field)
                if isinstance(value, str) and not value.strip():
                    code = "missing_field"
                elif field in {"timestamp", "onboarding_date", "effective_from", "effective_to"}:
                    code = "invalid_date"
                elif field == "amount":
                    code = "invalid_amount"
                elif field == "eur_per_unit":
                    code = "invalid_fx_rate"
                elif field == "currency":
                    code = "unsupported_currency"
                else:
                    code = "invalid_value"
                found.append(row_issue(table, row, code, error["msg"], field))
    frame = pd.DataFrame.from_dict(typed, orient="index", columns=list(schema.model_fields), dtype=object)
    frame.index = pd.Index(frame.index, name=SOURCE_ROW, dtype="int64")
    result = ValidatedTable(table, frame, rejected, set(), found)
    if table.frame.empty:
        result.issues.append(QualityIssue(source=str(table.source), code="empty_input", reason="CSV contains no data records"))
    _validate_identities(result)
    if table.kind == "fx_rates":
        _validate_fx_overlaps(result)
    report = result.report()
    logger.info("rows_validated", extra={"event": "rows_validated", "table": table.kind,
                "accepted_rows": report.accepted_rows, "quarantined_rows": report.quarantined_rows})
    return result


def validate_foreign_keys(transactions: ValidatedTable, customers: ValidatedTable) -> None:
    if not customers.frame.customer_id.is_unique or not customers.frame.account_id.is_unique:
        raise DataValidationError("Customer keys are not unique before joining")
    lookup = customers.frame.set_index("customer_id").to_dict(orient="index")
    supplied_ids = set(customers.input.frame.customer_id)
    for row, record in transactions.frame.to_dict(orient="index").items():
        customer = lookup.get(record["customer_id"])
        if customer is None:
            known = record["customer_id"] in supplied_ids
            transactions.quarantine([row], "invalid_customer" if known else "unknown_customer",
                                    "Customer profile is quarantined" if known else "Customer ID has no supplied profile", "customer_id")
        elif record["account_id"] != customer["account_id"]:
            transactions.quarantine([row], "account_mismatch", "Transaction account does not match the customer's account", "account_id")
        elif record["timestamp"].date() < customer["onboarding_date"]:
            transactions.quarantine([row], "pre_onboarding", "Transaction predates customer onboarding", "timestamp")


def match_fx_rates(transactions: ValidatedTable, rates: ValidatedTable) -> dict[int, int]:
    """Resolve one rate row per transaction before a many-to-one merge can take place."""
    by_currency = {currency: group.to_dict(orient="index") for currency, group in rates.frame.groupby("currency", sort=False)}
    matches: dict[int, int] = {}
    for row, record in transactions.frame.to_dict(orient="index").items():
        day = record["timestamp"].date()
        candidates = [rate_row for rate_row, rate in by_currency.get(record["currency"], {}).items()
                      if rate["effective_from"] <= day <= rate["effective_to"]]
        if len(candidates) != 1:
            code = "missing_fx_rate" if not candidates else "ambiguous_fx_rate"
            transactions.quarantine([row], code, "Transaction date must match exactly one valid currency rate", "currency,timestamp")
        else:
            matches[row] = candidates[0]
    return matches


def validate_analytical_data(frame: pd.DataFrame) -> None:
    """Post-join invariants fail closed rather than returning a corrupted dataset."""
    if set(frame.columns) != set(AnalyticalTransaction.model_fields):
        raise DataValidationError("Analytical columns do not match the joined schema")
    if not frame.index.is_unique or not frame.transaction_id.is_unique:
        raise DataValidationError("Join duplicated a transaction or its source row")
    for row, record in frame.to_dict(orient="index").items():
        try:
            AnalyticalTransaction.model_validate(record)
        except ValidationError as exc:
            raise DataValidationError(f"Post-join validation failed at source row {row}") from exc
