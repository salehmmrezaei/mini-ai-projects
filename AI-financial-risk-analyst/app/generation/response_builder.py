"""Preserve computed results, render verified claims, and fail closed on generation."""
from __future__ import annotations
import hashlib
import logging
logger = logging.getLogger(__name__)
from app.config import Settings
from app.generation.context_builder import build_context, EvidenceError
from app.generation.response_generator import ResponseGenerator
from app.generation.response_validator import validate_explanation
from app.schemas import ResponseEnvelope, ExecutionPlan, RuleSet, GenerationInfo, ErrorDetail, PolicyEvidenceResult

class ResponseBuilder:
    def __init__(self, settings: Settings | None = None, generator: ResponseGenerator | None = None):
        self.settings = settings or Settings.from_env()
        self.generator = generator or ResponseGenerator(self.settings)

    def build(self, base: ResponseEnvelope, plan: ExecutionPlan, rules: RuleSet, request: str = '') -> ResponseEnvelope:
        final = base.model_copy(deep=True)
        final.explanation=None
        final.citations=[]
        final.generation=None
        if not base.results: return final
        context = None
        original = [result.model_dump_json() for result in final.results]
        try:
            if hashlib.sha256(self.settings.policies_path.read_bytes()).hexdigest() != rules.policy_sha256:
                raise EvidenceError('Policy changed after execution')
            context = build_context(base,plan,rules,self.settings,self.generator.measure,request)
            if context.unsupported_tasks:
                if all(isinstance(item,PolicyEvidenceResult) for item in base.results) and not context.claims:
                    final.status='insufficient_evidence'
                    final.message='The supplied verified policy evidence does not support an answer to this request.'
                    final.errors=[]
                    final.generation=GenerationInfo(status='insufficient_evidence',configured_tokens=self.settings.num_ctx)
                    return final
                final.errors.append(ErrorDetail(code='insufficient_evidence',component='generation',
                    message='Some requested policy topics lack verified supporting evidence.'))
                final.status='partial'
            selection = validate_explanation(self.generator.generate(context),context,base,plan,rules,request)
            by_id = {claim.claim_id:claim for claim in context.claims}
            final.explanation='\n'.join(by_id[key].text + (' ['+', '.join(by_id[key].citation_ids)+']' if by_id[key].citation_ids else '')
                                         for key in selection.claim_ids)
            final.citations=[context.sources[key].model_copy(deep=True) for key in sorted(context.sources)]
            final.generation=GenerationInfo(status='validated',prompt_tokens=context.budget['prompt_tokens'],
                required_tokens=context.budget['required_tokens'],configured_tokens=self.settings.num_ctx,
                context_claims=len(context.claims),omitted_claims=context.omitted_claims,claim_ids=selection.claim_ids)
            if context.omitted_claims:
                final.message='Explanation uses a bounded subset; authoritative results remain unchanged and include all returned records.'
        except Exception as error:
            logger.warning('explanation_failed', extra={'event': 'explanation_failed', 'error_type': type(error).__name__})
            final.status='partial'
            final.explanation=None
            final.citations=[]
            final.errors.append(ErrorDetail(code='generation_failed',component='generation',
                                            message='Explanation could not be verified or generated; computed results and evidence are retained unchanged.'))
            final.generation=GenerationInfo(status='failed',configured_tokens=self.settings.num_ctx,
                prompt_tokens=context.budget.get('prompt_tokens') if context else None,
                context_claims=len(context.claims) if context else 0,omitted_claims=context.omitted_claims if context else 0)
        if [result.model_dump_json() for result in final.results] != original:
            raise EvidenceError('Response construction changed authoritative results')
        return ResponseEnvelope.model_validate(final.model_dump())
