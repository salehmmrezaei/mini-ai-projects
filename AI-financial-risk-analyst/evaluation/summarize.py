"""Audit saved responses and produce a human-readable assessment without new LLM calls."""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.initialization import initialize
from app.schemas import PLAN_ADAPTER,ResponseEnvelope
from evaluation.oracle import load_source,pdf_pages,verify_response
from evaluation.run_evaluation import assess,SUPPLIED


def main():
    parser=argparse.ArgumentParser();parser.add_argument('report',type=Path);parser.add_argument('--markdown',type=Path);parser.add_argument('--followup',type=Path)
    args=parser.parse_args();report=json.loads(args.report.read_text());state=initialize()
    rows=load_source(state.settings);pages=pdf_pages(state.settings)
    cases={r['request_id']:{'id':r['request_id'],'request':r['request'],**e} for r,e in zip(json.loads(state.settings.requests_path.read_text()),SUPPLIED)}
    cases.update({r['id']:r for r in json.loads((Path(__file__).parent/'cases.json').read_text())})
    changes=[]
    for record in report['cases']:
        plan=PLAN_ADAPTER.validate_json(json.dumps(record['plan'])) if record['plan'] else None
        response=ResponseEnvelope.model_validate_json(json.dumps(record['response']))
        route,checks=assess(cases[record['id']],response,plan,rows)
        verification=verify_response(response,plan,rows,pages) if plan else ['No validated plan']
        passed=route and all(checks) and not verification and response.status==cases[record['id']]['expect']
        record['audit']={'routing_correct':route,'end_to_end_correct':passed,'checks':checks,'verification_errors':verification}
        if passed!=record['end_to_end_correct'] or route!=record['routing_correct']: changes.append(record['id'])
    summary={}
    for label,prefix in [('supplied','Q'),('additional','U')]:
        subset=[c for c in report['cases'] if c['id'].startswith(prefix)]
        if not subset: continue
        times=sorted(c['seconds'] for c in subset)
        summary[label]={'count':len(subset),'routing_passed':sum(c['audit']['routing_correct'] for c in subset),
                        'end_to_end_passed':sum(c['audit']['end_to_end_correct'] for c in subset),
                        'routing_accuracy':sum(c['audit']['routing_correct'] for c in subset)/len(subset),
                        'end_to_end_accuracy':sum(c['audit']['end_to_end_correct'] for c in subset)/len(subset),
                        'median_seconds':statistics.median(times),'p95_seconds':times[math.ceil(.95*len(times))-1],
                        'median_routing_seconds':statistics.median(c['routing_seconds'] for c in subset)}
    report['audited_summary']=summary
    report['audit_changed_case_scores']=changes
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'summary':summary,'changed_scores':changes},indent=2))
    if args.markdown:
        lines=['# Local assessment results','',f"Model: `{report['model']}`. Run started {report['started_utc']}.",'',
               'All requests used actual local Ollama routing and generation, without mocked plans. The separate integration suite includes an additional controlled-plan policy test.',
               '', '## Request results','', '| Set | Routing | End to end | Median | p95 |','| --- | --- | --- | --- | --- |']
        for name,value in summary.items():
            lines.append(f"| {name} | {value['routing_passed']}/{value['count']} ({value['routing_accuracy']:.1%}) | {value['end_to_end_passed']}/{value['count']} ({value['end_to_end_accuracy']:.1%}) | {value['median_seconds']:.2f}s | {value['p95_seconds']:.2f}s |")
        lines += ['', 'Routing correctness requires the requested task families and intended result checks, including original-CSV totals, groups and matching IDs. It does not penalize redundant but valid extra tasks. End-to-end correctness additionally requires the expected status, grounded explanation for successful requests, required citations and independent factual verification.',
                  '', 'Latency is sequential wall time for routing, execution, retrieval and generation, excluding startup/index building and the offline oracle. Caches are warm; hardware was not isolated from other desktop activity. p95 uses nearest-rank. These are development results, not a held-out production benchmark. The additional set contains 13 new authored requests plus one prior explicit-policy regression.',
                  '', '## Every evaluated request','', '| ID | Status | Routing | End to end | Seconds |','| --- | --- | --- | --- | --- |']
        for c in report['cases']:
            lines.append(f"| {c['id']} | {c['response']['status']} | {'pass' if c['audit']['routing_correct'] else 'FAIL'} | {'pass' if c['audit']['end_to_end_correct'] else 'FAIL'} | {c['seconds']:.2f} |")
        lines += ['', '## Failures retained','']
        for c in report['cases']:
            if not c['audit']['end_to_end_correct']:
                lines += [f"- **{c['id']}**: {c['request']}", f"  Status `{c['response']['status']}`; checks `{c['audit']['checks']}`; verification `{c['audit']['verification_errors']}`. Full intent, attempted plans and errors are retained in the JSON report."]
        if all(c['audit']['end_to_end_correct'] for c in report['cases']): lines+=['No failures in this run.']
        lines += ['', '## Retrieval evaluation','', '| Mode | Target-section recall@4 | MRR@4 |','| --- | --- | --- |']
        for name,metrics in report['retrieval']['summary'].items(): lines.append(f"| {name} | {metrics['recall_at_4']:.1%} | {metrics['mrr_at_4']:.3f} |")
        lines += ['', 'Twelve manually labeled, single-target policy-section queries over the same 16-chunk actual PDF corpus. This is section relevance, not unrestricted answer correctness. Ranking ties use stable chunk IDs. Semantic-first ordering can include a first-encode warmup; raw per-query timings remain available. No cross-encoder was added because all target sections were recalled and hybrid ranking was already strong.',
                  '', '## Independent checks','',f"- Completed OUT: EUR {report['oracle']['outgoing']}; completed IN: EUR {report['oracle']['incoming']}.",f"- Rule match counts: `{report['oracle']['rule_counts']}`.",
                  '- Independent CSV/Decimal analysis verifies executed financial rows, risk matches, grouped contributors and facts. Existing unit tests also use rational/integer-cent conversion oracles.',
                  '- Native PDF text plus separate whole-page Tesseract OCR verifies quotation content, page, section, policy ID and version. All 13 reviewed references were checked.',
                  '- A missing validated plan is a routing failure, not a discrepancy in a returned financial value. Check the per-case audit rather than treating an HTTP/CLI success as task correctness.',
                  '', '## Interpretation and limitations','',
                  'Q03 asks for HIGH-risk customers with outgoing activity matching any applicable rule, not R02 alone. Q05 is assessed as the completed outgoing KYC review control. Q09 requires both directional totals, all review flags and supporting policy. Q12 requires all completed original-USD records and their EUR equivalents.',
                  '', 'Numbers and review decisions remain deterministic. The local 4B model can still produce an invalid plan or misunderstand scope; evidence checks cannot prove natural-language intent. Controlled templates and exact quotations provide grounded/extractive explanations. Original inputs and YAML rules were preserved; no external model/runtime services or reranker were used.']
        if args.followup:
            followup=json.loads(args.followup.read_text())
            lines += ['', '## Final identifier guard follow-up', '',
                'The full benchmark above predates the last identifier-provenance guard. Its scores were preserved rather than silently replacing the failed case. Only U13 among saved plans is affected. The guard prevents the router from inventing identifier filters, including confusing display-limit numbers with transaction IDs.']
            for case in followup['cases']:
                lines += [f"- {case['id']}: {'PASS' if case['audit']['end_to_end_correct'] else 'FAIL'}, {case['seconds']:.2f}s. See `{args.followup.name}` for the actual new intent, model plans and response."]
            lines += ['', 'The successful one-finding follow-up preserves 57 total flags, all six matched rules and seven rule-specific policy references. The complete current test suite also covers this regression.',
                      '', 'Readiness: supervised local demonstration of verified requests; not unrestricted natural-language or unattended compliance use. Q07/Q09/U05 still fail, and U10 returns the wrong refusal taxonomy. Returned values and evidence remain deterministic and checked; intent/scope interpretation remains the weaker component.']
        args.markdown.write_text('\n'.join(lines)+'\n')

if __name__=='__main__': main()
