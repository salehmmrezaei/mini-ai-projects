"""Deterministic conjunction and grouped-aggregate rule evaluation, with full evidence."""

from __future__ import annotations

import logging
import operator
from collections import defaultdict
from collections.abc import Mapping

from app.analysis.financial_analyzer import (
    AnalysisError, analysis_context, analytical_frame, decimal_aggregate, filter_rows,
)
from app.analysis.rule_loader import load_rules, validate_rules
from app.config import Settings
from app.data_processing.preprocessor import ProcessedFinancialData
from app.schemas import RiskFinding, RiskResult, RiskTask, RuleMatch, RuleSet

logger = logging.getLogger(__name__)
_COMPARE = {"eq": operator.eq, "gt": operator.gt, "gte": operator.ge, "lt": operator.lt, "lte": operator.le}


def evaluate_risk(
    data: ProcessedFinancialData, instruction: RiskTask | Mapping[str, object],
    rules: RuleSet | None = None, settings: Settings | None = None,
) -> RiskResult:
    settings = settings if settings is not None else Settings.from_env()
    explicit_limit = "limit" in (instruction.model_fields_set if isinstance(instruction, RiskTask) else instruction)
    payload = instruction.model_dump() if isinstance(instruction, RiskTask) else dict(instruction)
    if not explicit_limit:
        payload["limit"] = settings.default_result_limit
    task = RiskTask.model_validate(payload)
    rules = load_rules(settings=settings) if rules is None else validate_rules(rules)
    if task.limit > settings.max_result_rows or len(set(task.rule_ids)) != len(task.rule_ids):
        raise AnalysisError("invalid_parameters", "Risk limit or selected rule IDs are invalid")
    if task.depends_on:
        raise AnalysisError("unresolved_dependencies", "The orchestrator must resolve task dependencies first")
    if task.period and (task.period.start < rules.period.start or task.period.end > rules.period.end):
        raise AnalysisError("outside_policy_period", "The requested period exceeds verified policy coverage")
    frame = analytical_frame(data)
    eligible = frame.loc[frame.status.eq(rules.eligible_status)]
    eligible = filter_rows(eligible, [], rules.period)
    matches = defaultdict(list)
    for rule in sorted(rules.rules, key=lambda rule: rule.rule_id):
        candidates = filter_rows(eligible, rule.conditions)
        if not rule.group_by:
            for record in candidates.to_dict(orient="records"):
                facts = {condition.column: record[condition.column] for condition in rule.conditions}
                facts.update(amount_eur=record["amount_eur"], status=record["status"],
                             customer_id=record["customer_id"], local_date=record["local_date"].isoformat())
                # Date conditions are supported without losing JSON-safe evidence.
                facts = {key: value.isoformat() if hasattr(value, "isoformat") else value for key, value in facts.items()}
                matches[record["transaction_id"]].append(RuleMatch(
                    rule_id=rule.rule_id, transaction_ids=[record["transaction_id"]], facts=facts, sources=rule.sources,
                ))
            continue
        for keys, group in candidates.groupby(rule.group_by, sort=True, dropna=False):
            keys = keys if isinstance(keys, tuple) else (keys,)
            facts = {key: value.isoformat() if hasattr(value, "isoformat") else value for key, value in zip(rule.group_by, keys)}
            for condition in rule.conditions:
                if group[condition.column].nunique() == 1:
                    value = group[condition.column].iloc[0]
                    facts[condition.column] = value.isoformat() if hasattr(value, "isoformat") else value
            passed = True
            for condition in rule.aggregates:
                value = len(group) if condition.operation == "count" else decimal_aggregate(list(group[condition.column]), "sum")
                facts["count" if condition.operation == "count" else "sum_amount_eur"] = value
                if not _COMPARE[condition.operator](value, condition.threshold):
                    passed = False
            if passed:
                ids = sorted(group.transaction_id)
                facts.update(status=rules.eligible_status)
                match = RuleMatch(rule_id=rule.rule_id, transaction_ids=ids, facts=facts, sources=rule.sources)
                for transaction_id in ids:
                    matches[transaction_id].append(match)
    # Display restrictions never change the eligibility universe or grouped evidence.
    displayed = filter_rows(eligible, task.filters, task.period)
    findings = []
    for record in displayed.sort_values("transaction_id", kind="stable").to_dict(orient="records"):
        matched = matches.get(record["transaction_id"], [])
        if not matched or (task.rule_ids and not set(task.rule_ids) & {match.rule_id for match in matched}):
            continue
        findings.append(RiskFinding(
            transaction_id=record["transaction_id"], customer_id=record["customer_id"], matches=matched,
            priority="HIGH" if len(matched) >= 2 else "MEDIUM",
        ))
    findings.sort(key=lambda finding: (0 if finding.priority == "HIGH" else 1, finding.transaction_id))
    result = RiskResult(
        kind="risk", task_id=task.task_id, findings=findings[:task.limit], total_flagged=len(findings),
        matched_rule_ids=sorted({m.rule_id for f in findings for m in f.matches}),
        evaluated_transactions=len(displayed), truncated=len(findings) > task.limit,
        context=analysis_context(data, displayed, task.period or rules.period), policy_sources=rules.reporting_sources,
    )
    if len(frame) != len(filter_rows(frame, [], rules.period)):
        result.context.warnings.append("Transactions outside the verified policy period were not evaluated.")
    logger.info("risk_analysis_completed", extra={"event": "risk_analysis_completed", "evaluated_transactions": len(displayed),
                "flagged_transactions": len(findings)})
    return result
