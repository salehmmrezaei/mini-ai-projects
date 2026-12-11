import csv
import json
from datetime import datetime, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.config import PROJECT_ROOT
from app.schemas import (
    PLAN_ADAPTER, AggregateCondition, ComplianceRule, Customer, DataQualityReport,
    DateRange, ExecutionPlan, Filter, FinancialResult, FinancialTask, FXRate,
    PolicyReference, ResponseEnvelope, RiskFinding, RuleSet, Transaction, UserRequest,
)


def csv_rows(name):
    with (PROJECT_ROOT / "data" / name).open(newline="") as source:
        return list(csv.DictReader(source))


@pytest.fixture
def transaction_row():
    return next(row for row in csv_rows("transactions.csv") if row["transaction_id"] == "T00601")


@pytest.fixture
def policy_source():
    return {
        "source_id": "policy-p1-s2", "filename": "policies.pdf", "page": 1,
        "section": "2", "policy_id": "FIN-RISK-01", "version": "v1.0",
        "quote": "Thresholds are inclusive. Multiple rule IDs may apply to one transaction.",
    }


@pytest.fixture
def financial_result():
    return {
        "kind": "financial", "task_id": "totals", "operation": "sum",
        "rows": [{"value": Decimal("123.45")}], "total_rows": 1,
    }


def test_all_supplied_clean_rows_and_example_requests_match_contracts():
    # Row contracts only: this deliberately does not implement Phase 2 ingestion.
    assert len([Transaction.model_validate(row) for row in csv_rows("transactions.csv")]) == 615
    assert len([Customer.model_validate(row) for row in csv_rows("customers.csv")]) == 60
    assert len([FXRate.model_validate(row) for row in csv_rows("fx_rates.csv")]) == 4
    requests = json.loads((PROJECT_ROOT / "data/user_requests.json").read_text())
    assert len([UserRequest.model_validate(row) for row in requests]) == 16


def test_money_preserves_decimal_precision_and_serializes_as_a_string(transaction_row):
    transaction = Transaction.model_validate({**transaction_row, "amount": "0.10"})
    assert transaction.amount == Decimal("0.10")
    assert json.loads(transaction.model_dump_json())["amount"] == "0.10"
    assert Transaction.model_validate_json(transaction.model_dump_json()) == transaction


def test_json_numbers_cannot_bypass_exact_decimal_validation(transaction_row):
    with pytest.raises(ValidationError):
        Transaction.model_validate_json(json.dumps({**transaction_row, "amount": 0.1}))


@pytest.mark.parametrize("amount", [0.1, 100, True, "", "0", "-1", "1,250.50", "NaN", "Infinity", "1e3", " 1.00 ", "0.001", Decimal("NaN")])
def test_invalid_or_inexact_money_is_rejected(transaction_row, amount):
    with pytest.raises(ValidationError):
        Transaction.model_validate({**transaction_row, "amount": amount})


@pytest.mark.parametrize("timestamp", [
    "2026-11-31T12:00:00", "2026-11-01", "2026-11-01T12:00:00Z",
    "2026-11-01T12:00:00+01:00", 1793530800,
    datetime(2026, 11, 1, tzinfo=timezone.utc),
])
def test_nonlocal_or_invalid_timestamps_are_rejected(transaction_row, timestamp):
    with pytest.raises(ValidationError):
        Transaction.model_validate({**transaction_row, "timestamp": timestamp})


@pytest.mark.parametrize("field,value", [
    ("currency", " eur "), ("direction", " out "), ("status", "UNKNOWN"),
    ("channel", ""), ("counterparty_country", ""), ("description", " "),
    ("transaction_id", "bad id"),
])
def test_categories_and_required_fields_are_strict(transaction_row, field, value):
    with pytest.raises(ValidationError):
        Transaction.model_validate({**transaction_row, field: value})


def test_unknown_fields_cannot_carry_an_executable_instruction(transaction_row):
    with pytest.raises(ValidationError, match="extra_forbidden"):
        Transaction.model_validate({**transaction_row, "python": "arbitrary-code"})


def test_validation_error_text_does_not_echo_confidential_input(transaction_row):
    sensitive = "confidential-financial-value"
    with pytest.raises(ValidationError) as error:
        Transaction.model_validate({**transaction_row, "amount": sensitive})
    assert sensitive not in str(error.value)


@pytest.mark.parametrize("record_id", ["X0001", "X0002", "X0003", "X0004", "X0007", "X0008", "X0009", "X0010", "X0011", "X0012", "X0015"])
def test_dirty_fixture_exposes_row_level_validation_failures(record_id):
    row = next(row for row in csv_rows("edge_cases/transactions_dirty.csv") if row["transaction_id"] == record_id)
    with pytest.raises(ValidationError):
        Transaction.model_validate(row)


def test_untrusted_description_is_preserved_and_dataset_checks_are_deferred():
    rows = csv_rows("edge_cases/transactions_dirty.csv")
    injected = next(row for row in rows if row["transaction_id"] == "X0013")
    assert Transaction.model_validate(injected).description == injected["description"]
    # These are structurally valid rows. FK, duplicate and FX-period checks need the dataset.
    for record_id in ["T00601", "X0005", "X0006", "X0014"]:
        row = next(row for row in rows if row["transaction_id"] == record_id)
        assert Transaction.model_validate(row).transaction_id == record_id


def test_dirty_customer_fixture_rejects_bad_risk_kyc_dates_and_country():
    rows = csv_rows("edge_cases/customers_dirty.csv")
    for row in rows:
        if row["customer_id"] in {"C002", "C003", "C004", "C006"}:
            with pytest.raises(ValidationError):
                Customer.model_validate(row)


def test_date_ranges_and_fx_rates_validate_inclusive_boundaries():
    same_day = DateRange(start="2026-11-01", end="2026-11-01")
    assert same_day.start == same_day.end
    with pytest.raises(ValidationError):
        DateRange(start="2026-11-02", end="2026-11-01")
    for overrides in [{"eur_per_unit": "0"}, {"eur_per_unit": 0.92}, {"effective_to": "2026-10-31"}]:
        with pytest.raises(ValidationError):
            FXRate.model_validate({**csv_rows("fx_rates.csv")[0], **overrides})


@pytest.mark.parametrize("payload", [
    {"column": "amount_eur", "operator": "gte", "value": "10000.00"},
    {"column": "timestamp", "operator": "between", "value": ["2026-11-01T00:00:00", "2026-11-30T23:59:59"]},
    {"column": "kyc_status", "operator": "in", "value": ["PENDING", "EXPIRED"]},
])
def test_typed_filters_accept_supported_operands(payload):
    assert Filter.model_validate(payload).column == payload["column"]


@pytest.mark.parametrize("payload", [
    {"column": "amount_eur", "operator": "gte", "value": 10000},
    {"column": "amount_eur", "operator": "eq", "value": "1,000"},
    {"column": "status", "operator": "eq", "value": "UNKNOWN"},
    {"column": "status", "operator": "gte", "value": "COMPLETED"},
    {"column": "currency", "operator": "in", "value": "EUR"},
    {"column": "currency", "operator": "eq", "value": ["EUR"]},
    {"column": "amount_eur", "operator": "between", "value": ["2", "1"]},
    {"column": "amount_eur", "operator": "between", "value": ["1"]},
    {"column": "local_date", "operator": "eq", "value": "2026-11-31"},
    {"column": "residence_country", "operator": "eq", "value": "Italy"},
    {"column": "__class__", "operator": "eq", "value": "anything"},
    {"column": "amount_eur", "operator": "eval", "value": "anything"},
])
def test_filter_shape_types_and_allowlists_are_enforced(payload):
    with pytest.raises(ValidationError):
        Filter.model_validate(payload)


def test_financial_plan_prevents_mixing_original_currencies():
    payload = {"kind": "financial", "task_id": "sum", "operation": "sum", "column": "amount"}
    with pytest.raises(ValidationError, match="Original-currency"):
        FinancialTask.model_validate(payload)
    assert FinancialTask.model_validate({**payload, "group_by": ["currency"]})
    assert FinancialTask.model_validate({**payload, "filters": [{"column": "currency", "operator": "eq", "value": "USD"}]})
    assert FinancialTask.model_validate({**payload, "column": "amount_eur"})


@pytest.mark.parametrize("overrides", [
    {"operation": "sum", "column": "description"},
    {"operation": "mean", "column": "timestamp"},
    {"operation": "min", "column": "status"},
    {"operation": "list", "column": "amount_eur"},
    {"operation": "list", "group_by": ["risk_level"]},
    {"operation": "sum", "column": "amount_eur", "columns": ["amount_eur"]},
    {"group_by": ["risk_level", "risk_level"]},
    {"sort_by": [{"column": "description"}]},
    {"limit": 0}, {"limit": 1001}, {"limit": True}, {"sql": "SELECT *"},
])
def test_invalid_financial_parameters_are_rejected(overrides):
    with pytest.raises(ValidationError):
        FinancialTask.model_validate({"kind": "financial", "task_id": "task", "operation": "count", **overrides})


def test_multi_task_and_negative_plans_round_trip_with_discriminators():
    payload = {"kind": "execute", "tasks": [
        {"kind": "financial", "task_id": "totals", "operation": "sum", "column": "amount_eur"},
        {"kind": "risk", "task_id": "flags", "rule_ids": ["R03"]},
        {"kind": "policy", "task_id": "why", "depends_on": ["flags"], "question": "Explain the matched rules."},
        {"kind": "data_quality", "task_id": "quality"},
    ]}
    plan = PLAN_ADAPTER.validate_json(json.dumps(payload))
    assert isinstance(plan, ExecutionPlan)
    assert PLAN_ADAPTER.validate_json(PLAN_ADAPTER.dump_json(plan)) == plan
    assert PLAN_ADAPTER.validate_python({"kind": "clarification", "question": "Which country field?"}).kind == "clarification"
    assert PLAN_ADAPTER.validate_python({"kind": "unsupported", "reason": "Cannot fabricate records."}).kind == "unsupported"
    schema = PLAN_ADAPTER.json_schema()
    assert schema["discriminator"]["propertyName"] == "kind"
    assert schema["$defs"]["ExecutionPlan"]["properties"]["tasks"]["items"]["discriminator"]["propertyName"] == "kind"
    for name in ["ExecutionPlan", "ClarificationPlan", "UnsupportedPlan", "FinancialTask", "RiskTask", "PolicyTask", "DataQualityTask"]:
        assert "kind" in schema["$defs"][name]["required"]


@pytest.mark.parametrize("tasks", [
    [],
    [{"kind": "python", "task_id": "x", "code": "anything"}],
    [{"kind": "risk", "task_id": "x", "rule_ids": ["R99"]}],
    [{"kind": "risk", "task_id": "x", "rule_ids": ["R01", "R01"]}],
    [{"kind": "risk", "task_id": "x"}, {"kind": "risk", "task_id": "x"}],
    [{"kind": "risk", "task_id": "x", "depends_on": ["missing"]}],
    [{"kind": "risk", "task_id": "x", "depends_on": ["x"]}],
    [{"kind": "risk", "task_id": "x", "depends_on": ["y"]}, {"kind": "risk", "task_id": "y", "depends_on": ["x"]}],
])
def test_invalid_or_unexecutable_task_plans_are_rejected(tasks):
    with pytest.raises(ValidationError):
        PLAN_ADAPTER.validate_python({"kind": "execute", "tasks": tasks})


def test_policy_references_and_grouped_rule_contracts(policy_source):
    reference = PolicyReference.model_validate(policy_source)
    assert PolicyReference.model_validate({**policy_source, "version": None}).version is None
    rule = ComplianceRule(
        rule_id="R04", name="Daily cash review", sources=[reference],
        conditions=[Filter(column="direction", operator="eq", value="IN")],
        group_by=["customer_id", "local_date"], aggregates=[
            AggregateCondition(operation="count", operator="gte", threshold="3"),
            AggregateCondition(operation="sum", column="amount_eur", operator="gte", threshold="10000.00"),
        ],
    )
    assert RuleSet(period=DateRange(start="2026-11-01", end="2026-11-30"), rules=[rule]).eligible_status == "COMPLETED"
    for change in [{"page": 0}, {"filename": "../policies.pdf"}, {"quote": " "}]:
        with pytest.raises(ValidationError):
            PolicyReference.model_validate({**policy_source, **change})
    with pytest.raises(ValidationError):
        ComplianceRule.model_validate({**rule.model_dump(), "aggregates": []})
    with pytest.raises(ValidationError):
        AggregateCondition(operation="count", operator="gte", threshold="2.5")


def test_quality_report_accounts_for_each_row():
    report = {"source": "transactions.csv", "rows_read": 5, "accepted_rows": 2, "quarantined_rows": 2, "duplicate_rows": 1}
    assert DataQualityReport.model_validate(report).rows_read == 5
    with pytest.raises(ValidationError):
        DataQualityReport.model_validate({**report, "accepted_rows": 3})


def test_risk_priority_and_group_members_are_consistent(policy_source):
    match = {"rule_id": "R01", "transaction_ids": ["T1"], "facts": {"amount_eur": Decimal("10000.00")}, "sources": [policy_source]}
    payload = {"transaction_id": "T1", "customer_id": "C1", "matches": [match], "priority": "MEDIUM"}
    assert RiskFinding.model_validate(payload).priority == "MEDIUM"
    with pytest.raises(ValidationError):
        RiskFinding.model_validate({**payload, "priority": "HIGH"})
    assert RiskFinding.model_validate({**payload, "matches": [match, {**match, "rule_id": "R02"}], "priority": "HIGH"})
    with pytest.raises(ValidationError):
        RiskFinding.model_validate({**payload, "matches": [{**match, "transaction_ids": ["other"]}]})
    with pytest.raises(ValidationError):
        RiskFinding.model_validate({**payload, "matches": [{**match, "transaction_ids": ["T1", "T1"]}]})


def test_response_preserves_exact_values_and_partial_failures(financial_result):
    payload = {"request_id": "Q1", "status": "success", "results": [financial_result]}
    response = ResponseEnvelope.model_validate(payload)
    assert json.loads(response.model_dump_json())["results"][0]["rows"][0]["value"] == "123.45"
    assert ResponseEnvelope.model_validate_json(response.model_dump_json()).status == "success"
    partial = {**payload, "status": "partial", "errors": [{"code": "generation_unavailable", "component": "generation", "message": "Local model unavailable."}]}
    assert ResponseEnvelope.model_validate(partial).results == response.results
    with pytest.raises(ValidationError):
        ResponseEnvelope.model_validate({**payload, "errors": partial["errors"]})
    with pytest.raises(ValidationError):
        FinancialResult.model_validate({**financial_result, "rows": [{"value": 0.1}]})
    with pytest.raises(ValidationError):
        FinancialResult.model_validate({**financial_result, "total_rows": 2})


@pytest.mark.parametrize("status,extra", [
    ("clarification", {"questions": ["Which country field?"]}),
    ("unsupported", {"message": "Cannot invent transactions."}),
    ("insufficient_evidence", {"message": "No supplied cryptocurrency policy."}),
    ("invalid_input", {"errors": [{"code": "invalid_plan", "component": "routing", "message": "Invalid operation."}]}),
    ("execution_error", {"errors": [{"code": "timeout", "component": "routing", "message": "Local inference timed out."}]}),
])
def test_explicit_non_success_response_states(status, extra):
    assert ResponseEnvelope.model_validate({"request_id": "Q", "status": status, **extra}).status == status


@pytest.mark.parametrize("status", ["success", "partial", "clarification", "unsupported", "insufficient_evidence", "invalid_input", "execution_error"])
def test_response_states_cannot_be_empty_or_misleading(status):
    with pytest.raises(ValidationError):
        ResponseEnvelope(request_id="Q", status=status)
