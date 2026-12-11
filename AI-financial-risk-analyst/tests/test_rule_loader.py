import copy
from datetime import date

import pytest
import yaml

from app.analysis.rule_loader import RuleLoadError, load_rules
from app.config import Settings


def test_reviewed_rules_and_references_are_complete():
    rules = load_rules()
    assert [rule.rule_id for rule in rules.rules] == ["R01", "R02", "R03", "R04", "R05", "R06"]
    assert rules.period.start == date(2026, 11, 1) and rules.period.end == date(2026, 11, 30)
    assert rules.eligible_status == "COMPLETED"
    assert all(source.quote and source.version == "v1.0" for rule in rules.rules for source in rule.sources)
    assert rules.rules[3].group_by == ["customer_id", "local_date"]
    assert [str(condition.threshold) for condition in rules.rules[3].aggregates] == ["3", "10000.00"]


@pytest.fixture
def rule_document():
    return yaml.safe_load(Settings().rules_path.read_text())


@pytest.mark.parametrize("change", [
    "missing_rule", "duplicate_rule", "unknown_column", "invalid_operator", "floating_money",
    "missing_source", "wrong_page", "wrong_policy_id", "wrong_scope", "missing_group_date", "extra_group", "wrong_action",
])
def test_schema_and_semantic_errors_fail_closed(tmp_path, rule_document, change):
    document = copy.deepcopy(rule_document)
    if change == "missing_rule": document["rules"].pop()
    elif change == "duplicate_rule": document["rules"][1]["rule_id"] = "R01"
    elif change == "unknown_column": document["rules"][0]["conditions"][0]["column"] = "python"
    elif change == "invalid_operator": document["rules"][0]["conditions"][0]["operator"] = "execute"
    elif change == "floating_money": document["rules"][3]["aggregates"][1]["threshold"] = 10000.1
    elif change == "missing_source": document["rules"][0]["sources"] = []
    elif change == "wrong_page": document["rules"][4]["sources"][0]["page"] = 1
    elif change == "wrong_policy_id": document["rules"][0]["sources"][0]["policy_id"] = "invented"
    elif change == "wrong_scope": document["period"]["end"] = "2026-12-31"
    elif change == "missing_group_date": document["rules"][3]["group_by"] = ["customer_id"]
    elif change == "extra_group": document["rules"][3]["group_by"] = ["customer_id", "local_date", "description"]
    else: document["rules"][0]["action"] = "block"
    path = tmp_path / "rules.yaml"
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(RuleLoadError):
        load_rules(path)


@pytest.mark.parametrize("text", ["", "rules: []\nrules: []\n", "x: &x [1]\ny: *x\n", "!!python/object/apply:os.system ['false']"])
def test_empty_duplicate_alias_or_executable_yaml_is_rejected(tmp_path, text):
    path = tmp_path / "unsafe.yaml"
    path.write_text(text)
    with pytest.raises(RuleLoadError):
        load_rules(path)


def test_policy_content_change_requires_reverification(tmp_path):
    source = tmp_path / "policies.pdf"
    source.write_bytes(b"changed policy")
    with pytest.raises(RuleLoadError, match="has changed"):
        load_rules(policy_path=source)
