"""Execute validated plans in order, then build grounded responses without changing results."""
from __future__ import annotations
import logging
import time
from app.analysis.financial_analyzer import analyze_financial, AnalysisError
from app.analysis.risk_engine import evaluate_risk
from app.error_handler import error_detail, error_response
from app.generation.task_router import TaskRouter, validate_plan
from app.initialization import ApplicationState
from app.schemas import (ExecutionPlan, ClarificationPlan, UnsupportedPlan, FinancialTask, RiskTask,
                         PolicyTask, DataQualityResult, PolicyEvidenceResult, PolicyPassage,
                         ResponseEnvelope, ErrorDetail, RiskResult)
logger = logging.getLogger(__name__)

class Orchestrator:
    def __init__(self, state: ApplicationState, router: TaskRouter | None = None, generator=None) -> None:
        self.state = state
        self.generator = generator
        self.router = router or TaskRouter(state.settings, available_columns=list(state.data.analytical_data.columns))

    def run(self, request: str, request_id: str = 'request') -> ResponseEnvelope:
        try:
            plan = self.router.route(request)
            base = self.execute_plan(plan, request_id)
            if isinstance(plan, ExecutionPlan) and base.results:
                from app.generation.response_builder import ResponseBuilder
                return ResponseBuilder(self.state.settings,self.generator).build(base,plan,self.state.rules,request)
            return base
        except Exception as error:
            logger.warning('routing_failed', extra={'event': 'routing_failed', 'error_type': type(error).__name__})
            return error_response(request_id, error, 'routing')

    def execute_plan(self, value: object, request_id: str = 'request') -> ResponseEnvelope:
        try:
            plan = validate_plan(value, self.state.settings)
        except Exception as error:
            logger.warning('routing_failed', extra={'event': 'routing_failed', 'error_type': type(error).__name__})
            return error_response(request_id, error, 'routing')
        if isinstance(plan, ClarificationPlan):
            return ResponseEnvelope(request_id=request_id, status='clarification', questions=[plan.question])
        if isinstance(plan, UnsupportedPlan):
            return ResponseEnvelope(request_id=request_id, status='unsupported', message=plan.reason)
        results, errors, completed = [], [], {}
        insufficient = False
        for task in plan.tasks:
            started = time.perf_counter()
            if any(dependency not in completed for dependency in task.depends_on):
                errors.append(ErrorDetail(code='dependency_failed', component=task.task_id,
                                          message='A required task failed; dependent execution was skipped.'))
                continue
            try:
                # Components receive resolved ordering barriers, never unbound result expressions.
                resolved = task.model_copy(update={'depends_on': []})
                if isinstance(task, FinancialTask):
                    result = analyze_financial(self.state.data, resolved, self.state.settings)
                elif isinstance(task, RiskTask):
                    result = evaluate_risk(self.state.data, resolved, self.state.rules, self.state.settings)
                elif isinstance(task, PolicyTask):
                    risk_dependencies = [completed[key] for key in task.depends_on if isinstance(completed[key], RiskResult)]
                    ids = set(task.rule_ids)
                    ids.update(match.rule_id for dependency in risk_dependencies for finding in dependency.findings for match in finding.matches)
                    if ids:
                        result = PolicyEvidenceResult(kind='policy_evidence', task_id=task.task_id, evidence_status='exact',
                                                       sources=self.state.exact_evidence(sorted(ids)))
                    elif risk_dependencies:
                        result = PolicyEvidenceResult(kind='policy_evidence', task_id=task.task_id, evidence_status='no_matching_rules')
                    else:
                        passages = self.state.get_retriever().search(task.question, task.top_k)
                        result = PolicyEvidenceResult(kind='policy_evidence', task_id=task.task_id,
                            evidence_status='candidates' if passages else 'insufficient_evidence',
                            passages=[PolicyPassage.model_validate(item) for item in passages])
                    if result.evidence_status == 'insufficient_evidence':
                        insufficient = True
                        errors.append(ErrorDetail(code='insufficient_evidence', component=task.task_id, message='No supporting policy evidence was retrieved.'))
                        continue
                else:
                    names = {'transactions': 0, 'customers': 1, 'fx_rates': 2}
                    reports = list(self.state.data.quality_reports)
                    result = DataQualityResult(kind='data_quality', task_id=task.task_id,
                                               reports=reports if task.source == 'all' else [reports[names[task.source]]])
                results.append(result)
                completed[task.task_id] = result
                context = getattr(result, 'context', None)
                if context and context.data_status == 'partial':
                    errors.append(ErrorDetail(code='partial_input', component=task.task_id, message='Computed results cover validated records only; some inputs were quarantined.'))
            except Exception as error:
                logger.warning('task_failed', extra={'event': 'task_failed', 'task_kind': task.kind, 'error_type': type(error).__name__})
                errors.append(error_detail(error, task.task_id))
            logger.info('task_completed', extra={'event': 'task_completed', 'task_kind': task.kind,
                                                'duration_seconds': time.perf_counter() - started})
        if not results:
            if insufficient and all(error.code == 'insufficient_evidence' for error in errors):
                return ResponseEnvelope(request_id=request_id, status='insufficient_evidence', message='No supporting policy evidence was retrieved.')
            return ResponseEnvelope(request_id=request_id, status='execution_error', errors=errors)
        return ResponseEnvelope(request_id=request_id, status='partial' if errors else 'success', results=results, errors=errors)
