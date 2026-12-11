"""Map failures to bounded public JSON without echoing records, prompts or model output."""
from pydantic import ValidationError
from app.analysis.financial_analyzer import AnalysisError
from app.analysis.rule_loader import RuleLoadError
from app.data_processing.loader import DataLoadError
from app.data_processing.validator import DataValidationError
from app.generation.llm_client import LLMError
from app.generation.task_router import InvalidPlanError
from app.schemas import ErrorDetail, ResponseEnvelope

def error_detail(error: Exception, component: str) -> ErrorDetail:
    code = getattr(error, 'code', None)
    if code is None:
        code = {'IndexNotInitializedError': 'index_uninitialized', 'InvalidPlanError': 'invalid_plan',
                'ValidationError': 'invalid_input', 'RuleLoadError': 'invalid_rules', 'DataValidationError': 'invalid_dataset'}.get(type(error).__name__, 'execution_failed')
    messages = {'index_uninitialized': 'Policy index is uninitialized or incomplete; run with --init-index.',
                'invalid_plan': 'Local routing returned an invalid plan; no tasks were executed.',
                'dependency_failed': 'A required task failed; dependent execution was skipped.'}
    message = str(error) if isinstance(error, (LLMError, AnalysisError, DataLoadError, RuleLoadError, DataValidationError)) else messages.get(code, 'The component could not complete its task.')
    return ErrorDetail(code=code, component=component, message=message)

def error_response(request_id: str, error: Exception, component: str = 'execution') -> ResponseEnvelope:
    if isinstance(error, AnalysisError) and error.code == 'ambiguous_direction':
        return ResponseEnvelope(request_id=request_id, status='clarification', questions=[str(error)])
    invalid = isinstance(error, (InvalidPlanError, ValidationError, DataLoadError, RuleLoadError, DataValidationError))
    return ResponseEnvelope(request_id=request_id, status='invalid_input' if invalid else 'execution_error',
                            errors=[error_detail(error, component)])
