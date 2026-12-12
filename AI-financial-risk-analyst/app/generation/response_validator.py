"""Validate complete factual support rather than merely checking citation syntax."""
from app.generation.context_builder import ExplanationContext, EvidenceError, collect_claims
from app.schemas import ExplanationSelection, ResponseEnvelope, ExecutionPlan, RuleSet


def validate_explanation(value: dict, context: ExplanationContext, base: ResponseEnvelope,
                         plan: ExecutionPlan, rules: RuleSet, request: str = '') -> ExplanationSelection:
    selection = ExplanationSelection.model_validate(value)
    expected = {claim.claim_id for claim in context.claims}
    if len(set(selection.claim_ids)) != len(selection.claim_ids) or set(selection.claim_ids) != expected:
        raise EvidenceError('Generated claims are unknown, duplicated or incomplete')
    canonical, sources, _ = collect_claims(base,plan,rules,request)
    verified = {claim.claim_id:claim for claim in canonical}
    if set(context.sources) != {sid for claim in context.claims for sid in claim.citation_ids}:
        raise EvidenceError('Citation registry includes unsupported or unused sources')
    for claim in context.claims:
        # Equality covers text, monetary facts, decisions, transaction/rule IDs and
        # citation associations, not just whether a source ID happens to exist.
        if verified.get(claim.claim_id) != claim:
            raise EvidenceError('Claim facts or transaction/rule references changed')
        for source_id in claim.citation_ids:
            if context.sources.get(source_id) != sources.get(source_id) or source_id not in sources:
                raise EvidenceError('Citation identity, quotation or source metadata changed')
    return selection
