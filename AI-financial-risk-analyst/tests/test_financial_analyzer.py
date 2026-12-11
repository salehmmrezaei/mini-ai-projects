from collections import defaultdict
from decimal import Decimal, ROUND_DOWN, localcontext

import pytest
from pandas.testing import assert_frame_equal
from pydantic import ValidationError

from app.analysis.financial_analyzer import AnalysisError, analyze_financial, decimal_aggregate
from app.config import Settings
from app.data_processing.loader import load_financial_data
from app.data_processing.preprocessor import preprocess_financial_data
from app.data_processing.validator import DataValidationError
from app.schemas import FinancialTask


def query(data, **changes):
    return analyze_financial(data, {"kind": "financial", "task_id": "test", "operation": "sum",
                                   "column": "amount_eur", "filters": [{"column": "direction", "operator": "eq", "value": "OUT"}], **changes})


def test_completed_and_explicit_status_totals_match_source_oracle(analysis_data, source_oracle):
    for status in ["COMPLETED", "PENDING", "FAILED", "REVERSED"]:
        for direction in ["IN", "OUT"]:
            result = query(analysis_data, filters=[{"column": "status", "operator": "eq", "value": status},
                                                   {"column": "direction", "operator": "eq", "value": direction}])
            cents = sum(row["cents"] for row in source_oracle if row["status"] == status and row["direction"] == direction)
            assert result.rows[0]["value"] == Decimal(cents) / 100
            assert result.context.statuses == [status]
    assert query(analysis_data).rows == [{"value": Decimal("659984.27")}]


def test_grouping_ranking_and_limits_match_independent_source_totals(analysis_data, source_oracle):
    expected = defaultdict(int)
    for row in source_oracle:
        if row["status"] == "COMPLETED" and row["direction"] == "OUT":
            expected[row["residence_country"], row["risk_level"]] += row["cents"]
    result = query(analysis_data, group_by=["residence_country", "risk_level"], sort_by=[{"column": "value", "direction": "desc"}], limit=3)
    ranked = sorted(expected, key=lambda key: (-expected[key], key))
    assert result.total_rows == len(expected) and result.truncated
    assert [(row["residence_country"], row["risk_level"]) for row in result.rows] == ranked[:3]
    for row in result.rows:
        assert row["value"] == Decimal(expected[row["residence_country"], row["risk_level"]]) / 100


def test_monetary_directions_must_be_separate(analysis_data):
    with pytest.raises(AnalysisError, match="Choose IN or OUT"):
        query(analysis_data, filters=[])
    result = query(analysis_data, filters=[], group_by=["direction"])
    assert result.rows == [{"direction": "IN", "value": Decimal("618815.26")},
                           {"direction": "OUT", "value": Decimal("659984.27")}]


@pytest.mark.parametrize("operator,value", [("ne", "IN"), ("not_in", ["IN"]), ("in", ["OUT"])])
def test_exclusion_filters_can_unambiguously_scope_monetary_totals(analysis_data, operator, value):
    assert query(analysis_data, filters=[{"column": "direction", "operator": operator, "value": value}]).rows == [
        {"value": Decimal("659984.27")},
    ]


@pytest.mark.parametrize("operator,value,expected", [
    ("eq", "20", ["T2"]), ("ne", "20", ["T1", "T3"]), ("gt", "20", ["T3"]),
    ("gte", "20", ["T2", "T3"]), ("lt", "20", ["T1"]), ("lte", "20", ["T1", "T2"]),
    ("between", ["10", "20"], ["T1", "T2"]), ("in", ["10", "30"], ["T1", "T3"]),
    ("not_in", ["10", "30"], ["T2"]),
])
def test_generic_predicates(synthetic_data, operator, value, expected):
    data = synthetic_data(transactions=[{"transaction_id": f"T{i}", "amount": f"{i * 10}.00"} for i in [3, 1, 2]])
    result = query(data, operation="list", column=None, columns=["transaction_id"],
                   filters=[{"column": "amount_eur", "operator": operator, "value": value}])
    assert [row["transaction_id"] for row in result.rows] == expected


def test_all_aggregations_and_date_extrema(synthetic_data):
    data = synthetic_data(transactions=[{"transaction_id": "T1", "amount": "10.00"},
                                        {"transaction_id": "T2", "amount": "20.01"}])
    assert query(data, operation="mean").rows == [{"value": Decimal("15.01")}]
    assert query(data, operation="count", column=None).rows == [{"value": 2}]
    assert query(data, operation="count", column="amount_eur").context.reporting_currency is None
    assert query(data, operation="min").rows == [{"value": Decimal("10.00")}]
    assert query(data, operation="max").rows == [{"value": Decimal("20.01")}]
    assert query(data, operation="min", column="local_date").rows[0]["value"].isoformat() == "2026-11-23"


def test_decimal_aggregation_does_not_inherit_lossy_context():
    values = [Decimal("123456789012345678901234567890.01"), Decimal("0.02")]
    with localcontext() as context:
        context.prec = 2
        context.rounding = ROUND_DOWN
        assert decimal_aggregate(values, "sum") == Decimal("123456789012345678901234567890.03")
        assert decimal_aggregate([Decimal("0.01"), Decimal("0.02")], "mean") == Decimal("0.02")


def test_empty_selection_has_zero_sum_count_and_undefined_mean(analysis_data):
    filters = [{"column": "transaction_id", "operator": "eq", "value": "absent"},
               {"column": "direction", "operator": "eq", "value": "OUT"}]
    assert query(analysis_data, filters=filters).rows == [{"value": Decimal("0.00")}]
    assert query(analysis_data, operation="count", column=None, filters=filters).rows == [{"value": 0}]
    assert query(analysis_data, operation="mean", filters=filters).rows == [{"value": None}]
    assert query(analysis_data, filters=filters, group_by=["risk_level"]).rows == []


def test_date_boundaries_and_tie_breaks_are_reproducible(synthetic_data):
    data = synthetic_data(transactions=[
        {"transaction_id": "B", "timestamp": "2026-11-30T23:59:59", "amount": "1.00"},
        {"transaction_id": "A", "timestamp": "2026-11-30T00:00:00", "amount": "1.00"},
        {"transaction_id": "C", "timestamp": "2026-11-29T23:59:59", "amount": "1.00"},
    ])
    result = query(data, operation="list", column=None, columns=["transaction_id"],
                   period={"start": "2026-11-30", "end": "2026-11-30"}, sort_by=[{"column": "amount_eur"}])
    assert result.rows == [{"transaction_id": "A"}, {"transaction_id": "B"}]


def test_original_currency_totals_cannot_mix(analysis_data):
    with pytest.raises(ValidationError):
        query(analysis_data, column="amount")
    result = query(analysis_data, column="amount", group_by=["currency"])
    assert len(result.rows) == 4 and result.context.reporting_currency is None
    single = query(analysis_data, column="amount", filters=[{"column": "currency", "operator": "eq", "value": "USD"},
                                                            {"column": "direction", "operator": "eq", "value": "OUT"}])
    assert single.context.reporting_currency == "USD"
    excluded = query(analysis_data, column="amount", filters=[
        {"column": "currency", "operator": "not_in", "value": ["EUR", "GBP", "CHF"]},
        {"column": "direction", "operator": "ne", "value": "IN"},
    ])
    assert excluded.rows == single.rows and excluded.context.reporting_currency == "USD"


@pytest.mark.parametrize("changes", [{"operation": "eval"}, {"column": "__class__"}, {"limit": 0},
                                     {"filters": [{"column": "amount_eur", "operator": "gte", "value": 0.1}]}])
def test_invalid_instructions_never_execute(analysis_data, changes):
    with pytest.raises(ValidationError):
        query(analysis_data, **changes)


def test_mutated_model_instances_are_revalidated(analysis_data):
    task = FinancialTask(kind="financial", task_id="x", operation="count")
    task.operation = "arbitrary-code"
    with pytest.raises(ValidationError):
        analyze_financial(analysis_data, task)


def test_configured_limits_and_unresolved_dependencies_fail(analysis_data):
    with pytest.raises(AnalysisError):
        analyze_financial(analysis_data, {"kind": "financial", "task_id": "x", "operation": "count", "limit": 11},
                          Settings(max_result_rows=10, default_result_limit=10))
    with pytest.raises(AnalysisError):
        query(analysis_data, depends_on=["unresolved"])


def test_configured_default_limit_applies_when_not_explicit(analysis_data):
    result = analyze_financial(analysis_data, FinancialTask(kind="financial", task_id="x", operation="list"),
                               Settings(default_result_limit=2, max_result_rows=2))
    assert len(result.rows) == 2 and result.truncated


def test_ranking_preserves_distinct_large_close_decimal_values(synthetic_data):
    data = synthetic_data(transactions=[{"transaction_id": "A", "amount": "100000000000000000000.01"},
                                        {"transaction_id": "B", "amount": "100000000000000000000.02"}])
    result = query(data, operation="list", column=None, columns=["transaction_id", "amount_eur"],
                   sort_by=[{"column": "amount_eur", "direction": "desc"}])
    assert [row["transaction_id"] for row in result.rows] == ["B", "A"]


def test_partial_results_remain_marked_and_inputs_are_unchanged(analysis_data):
    before = analysis_data.analytical_data.copy(deep=True)
    query(analysis_data)
    assert_frame_equal(before, analysis_data.analytical_data)
    partial = preprocess_financial_data(load_financial_data(transactions_path=Settings().dirty_transactions_path))
    result = query(partial)
    assert result.context.data_status == "partial" and result.context.warnings
    assert result.rows[0]["value"] == Decimal("40000.00")


def test_missing_facts_are_rejected_before_filtering(synthetic_data):
    data = synthetic_data()
    data.analytical_data.loc[:, "kyc_status"] = None
    with pytest.raises(DataValidationError):
        query(data, operation="count", column=None)
