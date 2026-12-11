"""Load reviewed local YAML, rejecting unsafe syntax and invalid rule semantics."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import get_args

import yaml
from pydantic import ValidationError

from app.config import Settings
from app.schemas import RuleID, RuleSet


class RuleLoadError(ValueError):
    pass


def _check_yaml_keys(node: yaml.Node) -> None:
    if isinstance(node, yaml.MappingNode):
        seen = set()
        for key, value in node.value:
            if not isinstance(key, yaml.ScalarNode) or key.value in seen:
                raise RuleLoadError("YAML mappings require unique scalar keys")
            seen.add(key.value)
            _check_yaml_keys(value)
    elif isinstance(node, yaml.SequenceNode):
        for value in node.value:
            _check_yaml_keys(value)


def validate_rules(rules: RuleSet) -> RuleSet:
    """Structural semantics; policy truth is established by review and independent tests."""
    rules = RuleSet.model_validate(rules.model_dump())
    if {rule.rule_id for rule in rules.rules} != set(get_args(RuleID)):
        raise RuleLoadError("The verified policy requires all six distinct rule IDs")
    if not rules.policy_sha256:
        raise RuleLoadError("A reviewed source PDF digest is required")
    if rules.period.start.isoformat() != "2026-11-01" or rules.period.end.isoformat() != "2026-11-30":
        raise RuleLoadError("Rule scope must match the verified November 2026 policy")
    locations = {1: ("FIN-RISK-01", {"1", "2", "3"}), 2: ("FIN-RISK-01", {"4", "5", "6"}),
                 3: ("FIN-KYC-02", {"7", "8", "9"}), 4: ("FIN-REPORT-03", {"10", "11", "12"})}
    references = [*rules.reporting_sources, *(source for rule in rules.rules for source in rule.sources)]
    ids = {}
    for source in references:
        if source.filename != "policies.pdf" or source.version != "v1.0" or source.page not in {1, 2, 3, 4}:
            raise RuleLoadError("References must identify the reviewed four-page policy and version")
        policy_id, sections = locations[source.page]
        if source.policy_id != policy_id or source.section not in sections:
            raise RuleLoadError("Policy ID, page and section do not agree")
        if source.source_id in ids and ids[source.source_id] != source:
            raise RuleLoadError("A source ID cannot identify conflicting evidence")
        ids[source.source_id] = source
    if not {"1", "6", "9", "10", "11", "12"} <= {source.section for source in rules.reporting_sources}:
        raise RuleLoadError("Scope, data quality, escalation and reporting references are required")
    for rule in rules.rules:
        expected = {"R01": {(1, "2")}, "R02": {(1, "2")}, "R03": {(1, "2"), (2, "4")},
                    "R04": {(2, "5")}, "R05": {(3, "7")}, "R06": {(3, "8")}}
        if not expected[rule.rule_id] <= {(source.page, source.section) for source in rule.sources}:
            raise RuleLoadError("Rule references do not cover the verified policy sections")
        if any(condition.column in {"amount", "description"} for condition in rule.conditions):
            raise RuleLoadError("Monitoring rules must use converted EUR and structured facts")
        if rule.group_by and set(rule.group_by) != {"customer_id", "local_date"}:
            raise RuleLoadError("Grouped policy windows require exactly customer and local calendar date")
        if (rule.rule_id == "R04") != bool(rule.group_by):
            raise RuleLoadError("R04 is grouped; the other verified rules are transaction-level")
    return rules


def load_rules(path: str | Path | None = None, *, policy_path: str | Path | None = None,
               settings: Settings | None = None) -> RuleSet:
    settings = settings if settings is not None else Settings.from_env()
    path = Path(path) if path is not None else settings.rules_path
    policy = Path(policy_path) if policy_path is not None else settings.policies_path
    try:
        text = path.read_text(encoding="utf-8")
        if len(text) > 256_000:
            raise RuleLoadError("Rule configuration exceeds the supported size")
        if any(isinstance(token, (yaml.tokens.AnchorToken, yaml.tokens.AliasToken)) for token in yaml.scan(text)):
            raise RuleLoadError("YAML anchors and aliases are not supported")
        node = yaml.compose(text)
        if node is None:
            raise RuleLoadError("Rule configuration is empty")
        _check_yaml_keys(node)
        rules = validate_rules(RuleSet.model_validate(yaml.safe_load(text)))
        if hashlib.sha256(policy.read_bytes()).hexdigest() != rules.policy_sha256:
            raise RuleLoadError("Policy PDF has changed; verify the rules against the new source")
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError) as exc:
        raise RuleLoadError("Cannot load the verified rule configuration or policy source") from exc
    return rules
