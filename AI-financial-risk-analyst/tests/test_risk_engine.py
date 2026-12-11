from collections import Counter, defaultdict
from decimal import Decimal

import pytest

from app.analysis.financial_analyzer import AnalysisError
from app.analysis.risk_engine import evaluate_risk
from app.analysis.rule_loader import load_rules
from app.config import Settings
from app.data_processing.loader import load_financial_data
from app.data_processing.preprocessor import preprocess_financial_data
from app.data_processing.validator import DataValidationError


def run(data, **changes):
    return evaluate_risk(data, {"kind": "risk", "task_id": "risk", **changes})


def rule_ids(finding):
    return {match.rule_id for match in finding.matches}


def test_all_actual_matches_agree_with_independent_source_oracle(analysis_data, source_oracle):
    expected = defaultdict(set)
    deposits = defaultdict(list)
    for row in source_oracle:
        if row["status"] != "COMPLETED":
            continue
        tx = row["transaction_id"]
        if row["cents"] >= 1_000_000:
            expected[tx].add("R01")
        if row["direction"] == "OUT":
            if row["risk_level"] == "HIGH" and row["cents"] >= 500_000:
                expected[tx].add("R02")
            if row["channel"] == "WIRE" and row["counterparty_country"] in {"BR", "SG"} and row["cents"] >= 300_000:
                expected[tx].add("R03")
            if row["kyc_status"] in {"PENDING", "EXPIRED"}:
                expected[tx].add("R05")
            if row["account_status"] == "RESTRICTED":
                expected[tx].add("R06")
        if row["direction"] == "IN" and row["channel"] == "CASH":
            deposits[row["customer_id"], row["timestamp"][:10]].append(row)
    for group in deposits.values():
        if len(group) >= 3 and sum(row["cents"] for row in group) >= 1_000_000:
            for row in group:
                expected[row["transaction_id"]].add("R04")
    result = run(analysis_data)
    assert {finding.transaction_id: rule_ids(finding) for finding in result.findings} == dict(expected)
    assert result.total_flagged == 57 and result.evaluated_transactions == 556
    assert Counter(match.rule_id for finding in result.findings for match in finding.matches) == {
        "R01": 1, "R02": 2, "R03": 3, "R04": 3, "R05": 38, "R06": 10,
    }
    assert all(finding.priority == "MEDIUM" for finding in result.findings)
    assert result.context.period == load_rules().period


@pytest.mark.parametrize("rule,threshold,transaction,customer", [
    ("R01", "10000.00", {}, {}),
    ("R02", "5000.00", {}, {"risk_level": "HIGH"}),
    ("R03", "3000.00", {"channel": "WIRE", "counterparty_country": "BR"}, {}),
])
@pytest.mark.parametrize("offset", ["-0.01", "0.00", "0.01"])
def test_individual_thresholds_are_inclusive(synthetic_data, rule, threshold, transaction, customer, offset):
    amount = Decimal(threshold) + Decimal(offset)
    data = synthetic_data(transactions=[{**transaction, "amount": str(amount)}], customers=[customer])
    result = run(data)
    matched = {match.rule_id for finding in result.findings for match in finding.matches}
    assert (rule in matched) == (Decimal(offset) >= 0)


@pytest.mark.parametrize("status", ["PENDING", "FAILED", "REVERSED"])
def test_noncompleted_records_never_trigger_even_multiple_controls(synthetic_data, status):
    data = synthetic_data(transactions=[{"status": status, "amount": "20000.00", "channel": "WIRE", "counterparty_country": "BR"}],
                          customers=[{"risk_level": "HIGH", "kyc_status": "EXPIRED", "account_status": "RESTRICTED"}])
    assert run(data).findings == [] and run(data).evaluated_transactions == 0


@pytest.mark.parametrize("kyc", ["PENDING", "EXPIRED"])
def test_kyc_and_restricted_rules_ignore_amount_and_channel_but_require_outgoing(synthetic_data, kyc):
    customer = {"kyc_status": kyc, "account_status": "RESTRICTED"}
    outgoing = synthetic_data(transactions=[{"amount": "0.01", "channel": "CARD"}], customers=[customer])
    assert rule_ids(run(outgoing).findings[0]) == {"R05", "R06"}
    incoming = synthetic_data(transactions=[{"amount": "0.01", "direction": "IN"}], customers=[customer])
    assert run(incoming).findings == []


@pytest.mark.parametrize("transaction,customer", [
    ({"channel": "CARD", "counterparty_country": "BR"}, {}),
    ({"channel": "WIRE", "counterparty_country": "US"}, {}),
    ({"channel": "WIRE", "counterparty_country": "SG", "direction": "IN"}, {}),
])
def test_corridor_exceptions_do_not_trigger_r03(synthetic_data, transaction, customer):
    data = synthetic_data(transactions=[{**transaction, "amount": "3500.00"}], customers=[customer])
    assert all("R03" not in rule_ids(finding) for finding in run(data).findings)


def test_multiple_matches_priority_sources_and_selected_rule_filters(synthetic_data):
    data = synthetic_data(transactions=[{"amount": "10000.00", "channel": "WIRE", "counterparty_country": "SG"}],
                          customers=[{"risk_level": "HIGH", "kyc_status": "PENDING", "account_status": "RESTRICTED"}])
    result = run(data, rule_ids=["R03"])
    finding = result.findings[0]
    assert rule_ids(finding) == {"R01", "R02", "R03", "R05", "R06"}
    assert finding.priority == "HIGH"
    assert all(match.sources and finding.transaction_id in match.transaction_ids for match in finding.matches)
    corridor = next(match for match in finding.matches if match.rule_id == "R03")
    assert {(source.page, source.section) for source in corridor.sources} == {(1, "2"), (2, "4")}
    assert any(source.page == 4 and source.section == "12" for source in result.policy_sources)


@pytest.mark.parametrize("amounts,matched", [
    (["3333.33", "3333.33", "3333.34"], True),
    (["3333.33", "3333.33", "3333.33"], False),
    (["5000.00", "5000.00"], False),
])
def test_daily_cash_count_and_sum_are_both_inclusive(synthetic_data, amounts, matched):
    data = synthetic_data(transactions=[{"transaction_id": f"T{i}", "amount": amount, "direction": "IN", "channel": "CASH"}
                                        for i, amount in enumerate(amounts)])
    result = run(data)
    assert sum("R04" in rule_ids(finding) for finding in result.findings) == (len(amounts) if matched else 0)


def test_grouped_evidence_survives_transaction_filters_and_limits(analysis_data):
    result = run(analysis_data, filters=[{"column": "transaction_id", "operator": "eq", "value": "T00608"}], limit=1)
    match = result.findings[0].matches[0]
    assert match.rule_id == "R04"
    assert match.transaction_ids == ["T00608", "T00609", "T00610"]
    assert match.facts["sum_amount_eur"] == Decimal("10500.00") and match.facts["count"] == 3
    assert match.facts["local_date"] == "2026-11-27" and match.facts["channel"] == "CASH"


def test_cash_groups_do_not_cross_dates_customers_status_or_channel(synthetic_data):
    base = {"amount": "4000.00", "direction": "IN", "channel": "CASH"}
    rows = [
        {**base, "transaction_id": "A"},
        {**base, "transaction_id": "B", "timestamp": "2026-11-24T00:00:00"},
        {**base, "transaction_id": "C", "customer_id": "C2", "account_id": "A2"},
        {**base, "transaction_id": "D", "status": "PENDING"},
        {**base, "transaction_id": "E", "channel": "CARD"},
    ]
    data = synthetic_data(transactions=rows, customers=[{}, {"customer_id": "C2", "account_id": "A2"}])
    assert run(data).findings == []


def test_r04_and_r01_can_both_match_one_contributor(synthetic_data):
    data = synthetic_data(transactions=[{"transaction_id": f"T{i}", "amount": amount, "direction": "IN", "channel": "CASH"}
                                        for i, amount in enumerate(["10000.00", "1.00", "1.00"])])
    by_id = {finding.transaction_id: finding for finding in run(data).findings}
    assert rule_ids(by_id["T0"]) == {"R01", "R04"} and by_id["T0"].priority == "HIGH"
    assert by_id["T1"].priority == "MEDIUM"


def test_foreign_currency_comparison_uses_rounded_eur(synthetic_data):
    data = synthetic_data(transactions=[{"currency": "USD", "amount": "5500.00"}],
                          customers=[{"risk_level": "HIGH"}], rates=[{"currency": "USD", "eur_per_unit": "0.9200"}])
    match = run(data).findings[0].matches[0]
    assert match.rule_id == "R02" and match.facts["amount_eur"] == Decimal("5060.00")


def test_large_incoming_transaction_also_triggers_r01(synthetic_data):
    data = synthetic_data(transactions=[{"direction": "IN", "amount": "10000.00"}])
    assert rule_ids(run(data).findings[0]) == {"R01"}


def test_rounding_can_reach_an_inclusive_monitoring_threshold(synthetic_data):
    data = synthetic_data(transactions=[{"currency": "USD", "amount": "10000.00"}],
                          rates=[{"currency": "USD", "eur_per_unit": "0.9999995"}])
    finding = run(data).findings[0]
    assert rule_ids(finding) == {"R01"} and finding.matches[0].facts["amount_eur"] == Decimal("10000.00")


def test_redundant_deposit_does_not_inflate_group_count(synthetic_data):
    first = {"transaction_id": "A", "direction": "IN", "channel": "CASH", "amount": "5000.00"}
    second = {**first, "transaction_id": "B"}
    data = synthetic_data(transactions=[first, second, second])
    assert data.quality_reports[0].duplicate_rows == 1
    assert run(data).findings == []


def test_rule_configuration_drives_evaluation_instead_of_hardcoded_thresholds(synthetic_data):
    rules = load_rules()
    rules.rules[0].conditions[0].value = "10001.00"
    data = synthetic_data()
    assert evaluate_risk(data, {"kind": "risk", "task_id": "x"}, rules).findings == []


def test_bounded_results_and_known_policy_explanation(analysis_data):
    limited = run(analysis_data, limit=2)
    assert limited.total_flagged == 57 and limited.truncated and len(limited.findings) == 2
    specific = run(analysis_data, filters=[{"column": "transaction_id", "operator": "eq", "value": "T00611"}])
    assert specific.findings[0].matches[0].rule_id == "R03"
    assert specific.findings[0].matches[0].facts["counterparty_country"] == "BR"


def test_partial_data_and_missing_facts_are_never_proof_of_compliance(synthetic_data):
    data = preprocess_financial_data(load_financial_data(transactions_path=Settings().dirty_transactions_path))
    result = run(data)
    assert result.context.data_status == "partial" and result.context.warnings
    assert result.total_flagged == 4
    corrupted = synthetic_data()
    corrupted.analytical_data.loc[:, "kyc_status"] = None
    with pytest.raises(DataValidationError):
        run(corrupted)


def test_requests_outside_policy_scope_require_new_evidence(analysis_data):
    with pytest.raises(AnalysisError, match="exceeds verified policy coverage"):
        run(analysis_data, period={"start": "2026-11-01", "end": "2026-12-01"})


def test_configured_default_limit_and_policy_coverage_warning(synthetic_data):
    data = synthetic_data(transactions=[{}, {"transaction_id": "future", "timestamp": "2026-12-01T10:00:00"}],
                          rates=[{"effective_to": "2026-12-31"}])
    result = evaluate_risk(data, {"kind": "risk", "task_id": "x"},
                           settings=Settings(default_result_limit=1, max_result_rows=1))
    assert result.evaluated_transactions == 1 and len(result.findings) == 1
    assert any("outside" in warning for warning in result.context.warnings)
