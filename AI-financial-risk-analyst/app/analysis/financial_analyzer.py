"""Allowlisted Pandas queries; authoritative monetary arithmetic uses Decimal only."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from decimal import Context, Decimal, MAX_EMAX, MIN_EMIN, localcontext
from typing import get_args

import pandas as pd

from app.config import MONEY_QUANTUM, MONEY_ROUNDING, Settings
from app.data_processing.preprocessor import ProcessedFinancialData
from app.data_processing.validator import validate_analytical_data
from app.schemas import (
    AnalysisContext, Column, DateRange, Filter, FinancialResult, FinancialTask, _filter_value, categorical_scope,
)

logger = logging.getLogger(__name__)


class AnalysisError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


def analytical_frame(data: ProcessedFinancialData) -> pd.DataFrame:
    if data.status == "invalid_input":
        raise AnalysisError("insufficient_data", "No usable financial records are available")
    validate_analytical_data(data.analytical_data)
    return data.analytical_data.copy(deep=True)


def filter_rows(frame: pd.DataFrame, filters: Sequence[Filter], period: DateRange | None = None) -> pd.DataFrame:
    """AND predicates; no eval, query strings, SQL or dynamic expressions."""
    selected = frame
    if period is not None:
        selected = selected.loc[selected.local_date.between(period.start, period.end, inclusive="both")]
    for supplied in filters:
        condition = Filter.model_validate(supplied.model_dump())
        series = selected[condition.column]
        raw = condition.value if isinstance(condition.value, list) else [condition.value]
        values = [_filter_value(condition.column, value) for value in raw]
        op = condition.operator
        if op == "in":
            mask = series.isin(values)
        elif op == "not_in":
            mask = ~series.isin(values)
        elif op == "between":
            mask = series.between(values[0], values[1], inclusive="both")
        elif op == "eq":
            mask = series.eq(values[0])
        elif op == "ne":
            mask = series.ne(values[0])
        elif op == "gt":
            mask = series.gt(values[0])
        elif op == "gte":
            mask = series.ge(values[0])
        elif op == "lt":
            mask = series.lt(values[0])
        else:  # lte is the only remaining validated operator.
            mask = series.le(values[0])
        if series.isna().any():
            raise AnalysisError("missing_data", "A predicate column contains missing values")
        selected = selected.loc[mask]
    return selected.copy()


def decimal_aggregate(values: Sequence[Decimal], operation: str) -> Decimal | None:
    if any(not isinstance(value, Decimal) or not value.is_finite() for value in values):
        raise AnalysisError("invalid_money", "Monetary aggregation requires finite Decimals")
    if operation not in {"sum", "mean"}:
        raise AnalysisError("unsupported_operation", "Decimal aggregation supports sum and mean")
    if not values:
        return Decimal("0.00") if operation == "sum" else None
    precision = max(28, max(value.adjusted() for value in values)
                    - min(value.as_tuple().exponent for value in values) + len(str(len(values))) + 6)
    with localcontext(Context(prec=precision, rounding=MONEY_ROUNDING, Emax=MAX_EMAX, Emin=MIN_EMIN)):
        total = sum(values, Decimal("0.00"))
        if operation == "mean":
            return (total / Decimal(len(values))).quantize(MONEY_QUANTUM, rounding=MONEY_ROUNDING)
        return total


def analysis_context(
    data: ProcessedFinancialData, selected: pd.DataFrame, period: DateRange | None,
    reporting_currency: str | None = "EUR",
) -> AnalysisContext:
    if period is None and not selected.empty:
        period = DateRange(start=min(selected.local_date), end=max(selected.local_date))
    elif period is None and not data.analytical_data.empty:
        period = DateRange(start=min(data.analytical_data.local_date), end=max(data.analytical_data.local_date))
    warnings = ["Results cover validated records only; supplied data contains quarantined or missing records."] if data.status == "partial" else []
    return AnalysisContext(
        period=period, source_files=[report.source for report in data.quality_reports],
        input_currencies=sorted(set(selected.currency)), reporting_currency=reporting_currency,
        statuses=sorted(set(selected.status)), data_status=data.status, warnings=warnings,
    )


def _aggregate(frame: pd.DataFrame, task: FinancialTask) -> object:
    if task.operation == "count":
        return len(frame) if task.column is None else int(frame[task.column].count())
    values = frame[task.column]
    if task.operation in {"sum", "mean"}:
        return decimal_aggregate(list(values), task.operation)
    if values.empty:
        return None
    return min(values) if task.operation == "min" else max(values)


def analyze_financial(
    data: ProcessedFinancialData, instruction: FinancialTask | Mapping[str, object],
    settings: Settings | None = None,
) -> FinancialResult:
    settings = settings if settings is not None else Settings.from_env()
    explicit_limit = "limit" in (instruction.model_fields_set if isinstance(instruction, FinancialTask) else instruction)
    payload = instruction.model_dump() if isinstance(instruction, FinancialTask) else dict(instruction)
    if not explicit_limit:
        payload["limit"] = settings.default_result_limit
    task = FinancialTask.model_validate(payload)
    if task.limit > settings.max_result_rows:
        raise AnalysisError("invalid_limit", "Requested limit exceeds the configured maximum")
    if task.depends_on:
        raise AnalysisError("unresolved_dependencies", "The orchestrator must resolve task dependencies first")
    filters = list(task.filters)
    if not any(condition.column == "status" for condition in filters):
        filters.append(Filter(column="status", operator="eq", value="COMPLETED"))
    selected = filter_rows(analytical_frame(data), filters, task.period)
    if task.operation in {"sum", "mean"} and "direction" not in task.group_by:
        if len(categorical_scope("direction", filters)) > 1:
            raise AnalysisError("ambiguous_direction", "Choose IN or OUT, or group monetary totals by direction")
    if task.operation == "list":
        columns = task.columns or list(get_args(Column))
        # Stable transaction ID ties make ranking independent of source row order.
        output = selected.sort_values("transaction_id", kind="stable")
        if task.sort_by:
            output = output.sort_values([item.column for item in task.sort_by],
                                        ascending=[item.direction == "asc" for item in task.sort_by], kind="stable")
        rows = output.loc[:, columns].to_dict(orient="records")
    else:
        rows = []
        if task.group_by:
            for keys, group in selected.groupby(task.group_by, sort=True, dropna=False):
                keys = keys if isinstance(keys, tuple) else (keys,)
                rows.append({**dict(zip(task.group_by, keys)), "value": _aggregate(group, task)})
        else:
            rows.append({"value": _aggregate(selected, task)})
        if rows and task.sort_by:
            output = pd.DataFrame(rows, dtype=object).sort_values(
                [item.column for item in task.sort_by],
                ascending=[item.direction == "asc" for item in task.sort_by], kind="stable", na_position="last",
            )
            rows = output.to_dict(orient="records")
    currency = "EUR" if task.column == "amount_eur" and task.operation != "count" else None
    if task.column == "amount" and task.operation != "count":
        currencies = sorted(set(selected.currency))
        currency = currencies[0] if len(currencies) == 1 else None
    result = FinancialResult(
        kind="financial", task_id=task.task_id, operation=task.operation, column=task.column,
        rows=rows[:task.limit], total_rows=len(rows), truncated=len(rows) > task.limit,
        context=analysis_context(data, selected, task.period, currency),
    )
    logger.info("financial_analysis_completed", extra={"event": "financial_analysis_completed", "operation": task.operation,
                "matched_transactions": len(selected), "result_rows": len(rows)})
    return result
