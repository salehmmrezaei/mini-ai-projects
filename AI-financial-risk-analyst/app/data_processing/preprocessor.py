"""Audited normalization, safe joins and exact per-transaction EUR conversion."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from decimal import Context, Decimal, MAX_EMAX, MIN_EMIN, localcontext
from time import perf_counter
from typing import Literal

import pandas as pd

from app.config import MONEY_QUANTUM, MONEY_ROUNDING
from app.data_processing.loader import LoadedTable, RawFinancialData, SOURCE_ROW, TableKind
from app.data_processing.validator import (
    DataValidationError, ValidatedTable, match_fx_rates, row_issue,
    validate_analytical_data, validate_foreign_keys, validate_table,
)
from app.schemas import AnalyticalTransaction, DataQualityReport, QualityIssue

logger = logging.getLogger(__name__)
_UPPERCASE = {
    "currency", "direction", "channel", "counterparty_country", "status", "customer_type",
    "residence_country", "risk_level", "kyc_status", "account_status",
}


@dataclass(frozen=True)
class ProcessedFinancialData:
    analytical_data: pd.DataFrame
    transactions: pd.DataFrame
    customers: pd.DataFrame
    fx_rates: pd.DataFrame
    quality_reports: tuple[DataQualityReport, ...]
    quarantined: dict[TableKind, pd.DataFrame]
    duplicates: dict[TableKind, pd.DataFrame]

    @property
    def status(self) -> Literal["ready", "partial", "invalid_input"]:
        if self.analytical_data.empty:
            return "invalid_input"
        if any(report.quarantined_rows or any(issue.code == "empty_input" for issue in report.issues)
               for report in self.quality_reports):
            return "partial"
        return "ready"


def normalize_table(table: LoadedTable) -> tuple[LoadedTable, list[QualityIssue]]:
    """Normalize structured strings only; descriptions are retained byte-for-byte as text."""
    frame = table.frame.copy(deep=True)
    issues = []
    for column in frame.columns:
        if column == "description":
            continue
        for row, value in frame[column].items():
            if not isinstance(value, str):
                continue  # Strict row validation will reject unexpected scalar types.
            normalized = value.strip()
            if column in _UPPERCASE and normalized.isascii():
                normalized = normalized.upper()
            if normalized != value:
                frame.at[row, column] = normalized
                issues.append(row_issue(table, row, "normalized", "Trimmed structured whitespace and/or normalized categorical case", column))
    return LoadedTable(table.kind, table.source, frame), issues


def convert_to_eur(amount: Decimal, eur_per_unit: Decimal) -> Decimal:
    """Multiply exactly, then round each transaction half-up to EUR cents.

    A fresh context prevents ambient precision/rounding from changing the result.
    Its precision covers the exact product plus any digits needed by quantization.
    """
    if any(not isinstance(value, Decimal) or not value.is_finite() or value <= 0
           for value in (amount, eur_per_unit)):
        raise ValueError("Conversion requires positive, finite Decimal operands")
    precision = max(
        28, len(amount.as_tuple().digits) + len(eur_per_unit.as_tuple().digits),
        amount.adjusted() + eur_per_unit.adjusted() + 4,
    )
    context = Context(prec=precision, rounding=MONEY_ROUNDING, Emax=MAX_EMAX, Emin=MIN_EMIN)
    with localcontext(context):
        return (amount * eur_per_unit).quantize(MONEY_QUANTUM, rounding=MONEY_ROUNDING)


def _join_tables(
    transactions: ValidatedTable, customers: ValidatedTable, rates: ValidatedTable,
    rate_matches: dict[int, int],
) -> pd.DataFrame:
    if transactions.frame.empty:
        return pd.DataFrame(columns=list(AnalyticalTransaction.model_fields), dtype=object).rename_axis(SOURCE_ROW)
    left = transactions.frame.copy()
    left["_fx_row"] = pd.Series(rate_matches, dtype=object)
    customer_rows = customers.frame.rename(columns={"account_id": "customer_account_id"})
    fx_rows = rates.frame.rename_axis("_fx_row").reset_index()
    try:
        joined = left.reset_index().merge(
            customer_rows, on="customer_id", how="left", validate="many_to_one",
            sort=False, indicator="_customer_join",
        ).merge(
            fx_rows, on=["_fx_row", "currency"], how="left", validate="many_to_one",
            sort=False, indicator="_fx_join",
        )
    except pd.errors.MergeError as exc:
        raise DataValidationError("Financial joins failed their many-to-one constraints") from exc
    if len(joined) != len(left) or not joined._customer_join.eq("both").all() or not joined._fx_join.eq("both").all():
        raise DataValidationError("Join lost, duplicated or failed to match an accepted transaction")
    joined = joined.set_index(SOURCE_ROW).drop(columns=["_fx_row", "_customer_join", "_fx_join"])
    if set(joined.index) != set(left.index):
        raise DataValidationError("Join changed transaction source identities")
    joined = joined.loc[left.index].copy()
    joined["local_date"] = joined["timestamp"].map(lambda timestamp: timestamp.date())
    joined["amount_eur"] = pd.Series(
        [convert_to_eur(amount, rate) for amount, rate in zip(joined.amount, joined.eur_per_unit)],
        index=joined.index, dtype=object,
    )
    return joined.loc[:, list(AnalyticalTransaction.model_fields)]


def preprocess_financial_data(raw: RawFinancialData) -> ProcessedFinancialData:
    """Run the financial initialization pipeline; no financial/risk query engine is invoked."""
    started = perf_counter()
    validated = []
    for table in (raw.transactions, raw.customers, raw.fx_rates):
        normalized, issues = normalize_table(table)
        validated.append(validate_table(normalized, issues))
    transactions, customers, rates = validated
    validate_foreign_keys(transactions, customers)
    rate_matches = match_fx_rates(transactions, rates)
    analytical = _join_tables(transactions, customers, rates, rate_matches)
    validate_analytical_data(analytical)
    originals = {table.kind: table for table in (raw.transactions, raw.customers, raw.fx_rates)}
    result = ProcessedFinancialData(
        analytical_data=analytical, transactions=transactions.frame.copy(),
        customers=customers.frame.copy(), fx_rates=rates.frame.copy(),
        quality_reports=tuple(table.report() for table in validated),
        quarantined={table.input.kind: originals[table.input.kind].frame.loc[sorted(table.quarantined_rows)].copy()
                     for table in validated},
        duplicates={table.input.kind: originals[table.input.kind].frame.loc[sorted(table.duplicate_rows)].copy()
                    for table in validated},
    )
    logger.info("data_preprocessed", extra={"event": "data_preprocessed", "status": result.status,
                "transaction_rows": len(analytical), "duration_seconds": perf_counter() - started})
    return result
