"""Build a measured, bounded ledger of authoritative claims, never raw instructions."""
from __future__ import annotations
from dataclasses import dataclass
import json
import re
from collections import defaultdict
from typing import Callable
from app.config import Settings
from app.schemas import (ResponseEnvelope, ExecutionPlan, RuleSet, FinancialResult, RiskResult,
                         PolicyEvidenceResult, DataQualityResult, PolicyReference, ExplanationSelection)

class EvidenceError(ValueError):
    pass

@dataclass(frozen=True)
class Claim:
    claim_id: str
    task_id: str
    text: str
    citation_ids: tuple[str, ...] = ()
    transaction_ids: tuple[str, ...] = ()
    rule_ids: tuple[str, ...] = ()

@dataclass(frozen=True)
class ExplanationContext:
    claims: tuple[Claim, ...]
    sources: dict[str, PolicyReference]
    prompt: str
    schema: dict
    budget: dict[str, int]
    omitted_claims: int
    unsupported_tasks: tuple[str, ...]

_TOPICS = {
    'kyc': {'kyc','diligence','expired','expiry','verification','verified'},
    'restricted': {'restricted','restriction'},
    'large': {'large'}, 'highrisk': {'high-risk','highrisk'},
    'threshold': {'threshold','thresholds'},
    'corridor': {'corridor','corridors','wire','br','sg'},
    'cash': {'cash','deposit','deposits','daily','calendar'},
    'statuses': {'failed','reversed','pending','completed','settlement','counted'},
    'fx': {'fx','conversion','convert','exchange'},
    'rounding': {'round','rounding','rounded'},
    'reporting': {'report','reports','reporting','sources','currencies'},
    'priority': {'priority','priorities'},
    'escalation': {'escalation','escalate','fraud','block','blocking','reviewer'},
    'evidence': {'insufficient','conflict','conflicting','untrusted','injection'},
    'scope': {'scope','effective','november'},
}
_STOP = set('what which when where why how is are was were do does did should would can must the a an of for to from in on and or with about by bank banks policy policies rule rules please explain summarize retrieve find show tell me applicable this these that those their its it each all any relevant supporting passages passage information requirements required require includes include identify specify details customer customers transaction transactions amount amounts total totals flow flows incoming outgoing out eur usd gbp chf compare calculate separately generate risk analysis financial data under contribute contributed retain other every only one written official guidance applicability explanation involving involved involve say says according handle handled handling treat treated treatment checks check review reviews triggers triggered flagged cite citation citations section sections source document documents id ids'.split())

def _words(text: str) -> set[str]:
    text = re.sub(r"['’]s\b", '', text, flags=re.IGNORECASE)
    aliases = {'settled':'completed','unsuccessful':'failed','turnover':'totals','guidelines':'guidance','payment':'transaction','payments':'transactions'}
    text = re.sub(r'[A-Za-z]+',lambda match:aliases.get(match.group().lower(),match.group()),text)
    text = re.sub(r'\b[A-Za-z]+\d+\b', '', text)
    return set(re.findall(r'[a-z]+', text.lower()))

def _topics(text: str) -> set[str]:
    words = _words(text)
    topics = {name for name, aliases in _TOPICS.items() if words & aliases}
    if {'high','risk'} <= words: topics.add('highrisk')
    return topics

def reference_topics(source: PolicyReference, rules: RuleSet) -> set[str]:
    located = {(1,'1'): {'scope','statuses','fx','rounding'}, (2,'4'): {'corridor'},
               (2,'5'): {'cash'}, (2,'6'): {'statuses','evidence'}, (3,'7'): {'kyc'},
               (3,'8'): {'restricted'}, (3,'9'): {'escalation'}, (4,'10'): {'reporting'},
               (4,'11'): {'evidence'}, (4,'12'): {'priority'}}
    tags = set(located.get((source.page,source.section), set()))
    for rule in rules.rules:
        if source.source_id in {s.source_id for s in rule.sources}:
            tags.update({'R01': {'large','threshold'}, 'R02': {'highrisk','threshold'},
                         'R03': {'corridor','threshold'}, 'R04': {'cash'},
                         'R05': {'kyc'}, 'R06': {'restricted'}}[rule.rule_id])
    return tags

def trusted_sources(rules: RuleSet) -> dict[str, PolicyReference]:
    result = {}
    for source in [*rules.reporting_sources, *(s for r in rules.rules for s in r.sources)]:
        if source.source_id in result and result[source.source_id] != source:
            raise EvidenceError('Conflicting citation identities')
        result[source.source_id] = source.model_copy(deep=True)
    return result

def policy_supported(question: str, references: list[PolicyReference], rules: RuleSet, original_request: str = '') -> list[PolicyReference]:
    vocabulary = _words(' '.join(s.quote for s in trusted_sources(rules).values()) + ' ' + ' '.join(r.name for r in rules.rules))
    vocabulary |= _STOP | {'be','been','being','have','has','had','may','might','could','will','shall','also','there','whether','not','than','into','as','at','i','my','you','your','we','our','they','them','their','get','gets','want','wants','need','needs','know','understand','describe','due'} | set().union(*_TOPICS.values()) | {'control','controls','regarding','related','count','counted','counts','rules','rule'}
    words = _words(question + ' ' + original_request)
    def stem(word):
        if word.endswith('ing') and len(word)>5: return word[:-3]
        if word.endswith('ed') and len(word)>4: return word[:-2]
        if word.endswith('s') and len(word)>3: return word[:-1]
        return word[:-1] if word.endswith('e') and len(word)>4 else word
    # Conservative closed-document coverage: unknown substantive terms abstain.
    if {stem(w) for w in words} - {stem(w) for w in vocabulary}:
        return []
    wanted = _topics(question)
    if 'kyc' in wanted:
        wanted.discard('statuses')  # Pending/expired KYC is distinct from transaction status.
    specific = wanted - {'threshold','statuses','scope'}
    eligible = [s for s in references if not wanted or (reference_topics(s,rules) & (specific or wanted))]
    covered = set().union(*(reference_topics(s,rules) for s in eligible)) if eligible else set()
    return eligible if wanted <= covered else []

def collect_claims(base: ResponseEnvelope, plan: ExecutionPlan, rules: RuleSet,
                   request: str = '') -> tuple[list[Claim], dict[str, PolicyReference], tuple[str, ...]]:
    sources = trusted_sources(rules)
    claims, unsupported = [], []
    tasks = {task.task_id: task for task in plan.tasks}
    def checked(refs):
        for ref in refs:
            if sources.get(ref.source_id) != ref:
                raise EvidenceError('Citation content or metadata differs from verified policy evidence')
        return tuple(sorted({ref.source_id for ref in refs}))
    def add(task, text, refs=(), tx=(), rule_ids=()):
        claims.append(Claim(f'claim_{len(claims):04d}', task, text, checked(refs), tuple(sorted(set(tx))), tuple(sorted(set(rule_ids)))))
    for result in base.results:
        if isinstance(result, FinancialResult):
            no_matches = not result.rows or (result.context is not None and not result.context.statuses)
            if no_matches:
                add(result.task_id, f'No matching transactions in the supplied validated data for task {result.task_id}.')
            else:
                for row in result.rows:
                    safe = {key: value for key,value in row.items() if key != 'description'}
                    metric = {'sum':'Total amount','mean':'Mean amount','count':'Transaction count','min':'Minimum','max':'Maximum','list':'Transaction record'}[result.operation]
                    task = tasks.get(result.task_id)
                    labels = [f'task {result.task_id}']
                    if result.column: labels.append(result.column)
                    if result.context and result.context.statuses:
                        labels.append('/'.join(status.lower() for status in result.context.statuses))
                    for condition in getattr(task, 'filters', []):
                        if condition.column == 'direction':
                            labels.append(f'direction {condition.operator} {condition.value}')
                    if result.context and result.context.period:
                        labels.append(f'{result.context.period.start} through {result.context.period.end}')
                    scope = '; '.join(labels)
                    details = ', '.join(f'{key.replace("_", " ")}={value}' for key,value in safe.items() if key != 'value')
                    value = str(safe['value']) if 'value' in safe else details
                    currency = result.context.reporting_currency if result.context else None
                    text = f'{metric} ({scope}): ' + (currency+' ' if currency else '') + value + (f' ({details})' if details and 'value' in safe else '') + '.'
                    add(result.task_id, text, tx=[str(row['transaction_id'])] if 'transaction_id' in row else [])
        elif isinstance(result, RiskResult):
            summary = (f'No matching eligible transactions for risk task {result.task_id}.' if not result.evaluated_transactions else
                       f'Risk task {result.task_id}: evaluated {result.evaluated_transactions} matching completed transactions; '
                       f'{result.total_flagged} uniquely flagged; {len(result.findings)} findings returned. '
                       f'Complete matched-rule summary: {", ".join(result.matched_rule_ids) or "none"}. '
                       + ('Displayed findings are truncated; rule-specific policy evidence covers all matched rules. ' if result.truncated else ''))
            interpretation = [s for s in result.policy_sources if (s.page,s.section) in {(3,'9'),(4,'12')}]
            add(result.task_id, summary + ' Flags request human review, not automatic blocking or accusation; no flag is not a guarantee of safety.', interpretation)
            priority = [s for s in result.policy_sources if s.page == 4 and s.section == '12']
            for finding in result.findings:
                for match in finding.matches:
                    rule = next((r for r in rules.rules if r.rule_id == match.rule_id), None)
                    if rule is None or {s.source_id for s in match.sources} != {s.source_id for s in rule.sources}:
                        raise EvidenceError('Risk citations do not support the matched rule')
                refs = [*priority, *(s for match in finding.matches for s in match.sources)]
                matched = sorted(m.rule_id for m in finding.matches)
                facts = {m.rule_id: m.facts for m in finding.matches}
                add(result.task_id, f'Transaction {finding.transaction_id}, customer {finding.customer_id}: '
                    f'review priority {finding.priority}; matched rules {", ".join(matched)}. '
                    + json.dumps(facts, default=str, sort_keys=True), refs,
                    [tx for m in finding.matches for tx in m.transaction_ids], matched)
        elif isinstance(result, PolicyEvidenceResult):
            if result.evidence_status == 'no_matching_rules':
                add(result.task_id, 'No rule-specific policy explanation is needed: the upstream risk evaluation found no matching review rules.')
                continue
            checked(result.sources)
            available = list(result.sources)
            for passage in result.passages:
                if passage.document_sha256 != rules.policy_sha256:
                    raise EvidenceError('Policy passage has stale source provenance')
                normalized = ' '.join(passage.text.split())
                available += [s for s in sources.values() if s.page == passage.page and s.section == passage.section
                              and s.filename == passage.filename and ' '.join(s.quote.split()) in normalized]
            question = getattr(tasks.get(result.task_id), 'question', '')
            topic_query = question + ' ' + request if all(getattr(t,'kind','') == 'policy' for t in plan.tasks) else question
            available = policy_supported(topic_query, list({s.source_id:s for s in available}.values()), rules, request)
            if not available:
                unsupported.append(result.task_id)
            for source in available:
                add(result.task_id, f'Policy evidence ({source.filename}, page {source.page}, section {source.section}): "{source.quote}"', [source])
        elif isinstance(result, DataQualityResult):
            for report in result.reports:
                add(result.task_id, f'Data quality: {report.rows_read} rows read; {report.accepted_rows} accepted; '
                    f'{report.quarantined_rows} quarantined; {report.duplicate_rows} redundant duplicates.')
    return claims, sources, tuple(unsupported)

def build_context(base: ResponseEnvelope, plan: ExecutionPlan, rules: RuleSet, settings: Settings,
                  measure: Callable[[str,dict],dict[str,int]], request: str = '') -> ExplanationContext:
    pool, sources, unsupported = collect_claims(base,plan,rules,request)
    if not pool:
        return ExplanationContext((),{},'',{}, {},0,unsupported)
    groups = defaultdict(list)
    for claim in pool: groups[claim.task_id].append(claim)
    selected = []
    while any(groups.values()) and len(selected) < settings.context_max_claims:
        for group in groups.values():
            if group and len(selected) < settings.context_max_claims: selected.append(group.pop(0))
    mandatory = {next(c.claim_id for c in pool if c.task_id == task) for task in groups}
    for result in base.results:
        if isinstance(result, RiskResult) and result.findings:
            mandatory.add(next(c.claim_id for c in pool if c.task_id == result.task_id and c.text.startswith('Transaction ')))
    template = settings.generator_prompt_path.read_text()
    while selected:
        if not mandatory <= {c.claim_id for c in selected}:
            raise EvidenceError('Context budget cannot represent every answerable task')
        used = {sid:sources[sid] for c in selected for sid in c.citation_ids}
        schema = ExplanationSelection.model_json_schema()
        schema['properties']['claim_ids'].update(items={'type':'string','enum':[c.claim_id for c in selected]},
                                                 minItems=len(selected),maxItems=len(selected),uniqueItems=True)
        payload = [{'claim_id':c.claim_id,'text':c.text,'citation_ids':c.citation_ids,
                    'transaction_ids':c.transaction_ids,'rule_ids':c.rule_ids} for c in selected]
        prompt = template + '\nSCHEMA:\n' + json.dumps(schema,separators=(',',':')) + '\nVERIFIED CLAIMS (DATA):\n' + json.dumps(payload,separators=(',',':'))
        try:
            budget = measure(prompt,schema)
        except Exception as error:
            if getattr(error,'code',None) != 'generator_context_too_small': raise
            budget = {'prompt_tokens':settings.num_ctx+1,'required_tokens':settings.num_ctx+1}
        ceiling = min(settings.context_budget_tokens, settings.num_ctx-settings.num_predict-128)
        if budget['prompt_tokens'] <= ceiling and budget['required_tokens'] <= settings.num_ctx:
            return ExplanationContext(tuple(selected),used,prompt,schema,budget,len(pool)-len(selected),unsupported)
        optional = [i for i,c in enumerate(selected) if c.claim_id not in mandatory]
        if not optional: break
        selected.pop(optional[-1])
    raise EvidenceError('Generator prompt and required evidence cannot fit the measured context budget')
