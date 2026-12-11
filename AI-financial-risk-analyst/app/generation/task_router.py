"""Schema-constrained intent planning with structural and execution semantic checks."""
from __future__ import annotations
import json
import re
from typing import get_args
from pydantic import ValidationError
from app.config import Settings, MAX_ROUTER_REQUEST_CHARS
from app.generation.llm_client import OllamaClient
from app.schemas import (PLAN_ADAPTER, Column, Operation, FilterOperator, ExecutionPlan,
                         FinancialTask, RiskTask, ClarificationPlan, Plan, categorical_scope)

class InvalidPlanError(ValueError):
    pass

def validate_plan(value: object, settings: Settings | None = None) -> Plan:
    try:
        plan = PLAN_ADAPTER.validate_python(value.model_dump(exclude_unset=True) if hasattr(value, 'model_dump') else value)
    except ValidationError as error:
        raise InvalidPlanError('Router produced an invalid or unsupported plan') from error
    if isinstance(plan, ExecutionPlan):
        for task in plan.tasks:
            if settings and 'limit' in task.model_fields_set and getattr(task, 'limit', 0) > settings.max_result_rows:
                raise InvalidPlanError('Task limit exceeds the configured maximum')
            if isinstance(task, FinancialTask) and task.operation in {'sum', 'mean'}:
                if 'direction' not in task.group_by and len(categorical_scope('direction', task.filters)) > 1:
                    return ClarificationPlan(kind='clarification', question='Should monetary totals use IN, OUT, or be grouped by direction?')
    return plan

class TaskRouter:
    def __init__(self, settings: Settings | None = None, client: OllamaClient | None = None,
                 available_columns: list[str] | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self.client = client or OllamaClient(self.settings)
        self.columns = sorted(set(available_columns if available_columns is not None else get_args(Column)) & set(get_args(Column)))

    def prompt(self, request: str) -> tuple[str, dict]:
        if not isinstance(request, str) or not request.strip() or len(request) > MAX_ROUTER_REQUEST_CHARS:
            raise InvalidPlanError('Request must contain 1..4000 characters')
        schema = PLAN_ADAPTER.json_schema()
        for name in ('FinancialTask', 'RiskTask'):
            schema['$defs'][name]['properties']['limit'].update(
                maximum=self.settings.max_result_rows, default=self.settings.default_result_limit)
        text = self.settings.router_prompt_path.read_text()
        text = text.replace('COLUMNS', json.dumps(self.columns)).replace('OPERATIONS', json.dumps(get_args(Operation)))
        text = text.replace('FILTER_OPERATORS', json.dumps(get_args(FilterOperator)))
        text = text.replace('MAX_LIMIT', str(self.settings.max_result_rows)).replace('DEFAULT_LIMIT', str(self.settings.default_result_limit))
        return text + '\n' + json.dumps(schema, separators=(',', ':')) + '\nREQUEST JSON:\n' + json.dumps(request), schema

    def route(self, request: str) -> Plan:
        prompt, schema = self.prompt(request)
        content = self.client.plan_json(prompt, schema)
        try:
            plan = validate_plan(json.loads(content), self.settings)
            # This known schema ambiguity requires a user choice even if the LLM
            # guesses a valid column. No values or answers are inferred here.
            if isinstance(plan, ExecutionPlan) and any(isinstance(task, (FinancialTask, RiskTask)) for task in plan.tasks):
                country = re.search(r'\bcountr(?:y|ies)\b', request, re.IGNORECASE)
                qualified = re.search(r'\bresiden(?:ce|t|ts|cy)\b|counterparty|residence_country|counterparty_country', request, re.IGNORECASE)
                if country and not qualified:
                    return ClarificationPlan(kind='clarification', question='Should country mean customer residence_country or transaction counterparty_country?')
            return plan
        except (ValueError, TypeError) as error:
            raise InvalidPlanError('Router response failed JSON or plan validation') from error
