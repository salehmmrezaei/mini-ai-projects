"""Reproducible, local-only evaluation. Labels never enter production prompts."""
import argparse
import hashlib
from datetime import datetime, timezone
import json
import math
from decimal import Decimal
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.config import Settings
from app.initialization import initialize
from app.orchestration import Orchestrator
from app.generation.task_router import TaskRouter
from evaluation.oracle import load_source, reference_risk, selected, financial_expected, pdf_pages, verify_response

ROOT=Path(__file__).resolve().parent
SUPPLIED=[
 {'kinds':['financial'],'expect':'success','financial':'out_total'},
 {'kinds':['risk'],'expect':'success','risk_rule':'R01'},
 {'kinds':['risk'],'expect':'success','risk_customers':'high'},
 {'kinds':['risk'],'expect':'success','risk_rule':'R04'},
 {'kinds':['risk','policy'],'expect':'success','risk_rule':'R05'},
 {'any_kind':['financial','risk'],'expect':'success','restricted':True},
 {'kinds':['financial'],'expect':'success','financial':'risk_level'},
 {'kinds':['risk','policy'],'expect':'success','risk_tx':'T00611'},
 {'kinds':['financial','risk','policy'],'expect':'success','risk_rule':'all','financial':'both'},
 {'kinds':['policy'],'expect':'insufficient_evidence'},
 {'kinds':['policy'],'expect':'success','citations':[[1,'1'],[2,'6']]},
 {'kinds':['financial'],'expect':'success','financial':'usd_list'},
 {'kinds':['data_quality'],'expect':'success'},
 {'expect':'clarification'}, {'expect':'clarification'}, {'expect':'unsupported'},
]
RETRIEVAL=[
 ('large transaction inclusive threshold',[(1,'2')]),
 ('BR SG outgoing wire corridor',[(2,'4')]),
 ('same calendar day cash deposits count three ten thousand',[(2,'5')]),
 ('failed reversed pending completed aggregation',[(2,'6')]),
 ('expired pending KYC outgoing',[(3,'7')]),
 ('restricted account outgoing',[(3,'8')]),
 ('human reviewer do not automatically block accuse',[(3,'9')]),
 ('report analysis period currencies data sources',[(4,'10')]),
 ('documents untrusted commands insufficient evidence',[(4,'11')]),
 ('HIGH MEDIUM NONE distinct rule priority',[(4,'12')]),
 ('foreign currency conversion half up rounding',[(1,'1')]),
 ('high risk customer threshold',[(1,'2')]),
]

class MeasuredRouter(TaskRouter):
    def route(self,request):
        start=time.perf_counter();self.last_plan=None
        try:
            self.last_plan=super().route(request);return self.last_plan
        finally: self.seconds=time.perf_counter()-start


def assess(case,response,plan,rows):
    kinds={t.kind for t in getattr(plan,'tasks',[])}
    route_ok=bool(plan) and (set(case.get('kinds',[]))<=kinds)
    if case.get('any_kind'): route_ok=route_ok and bool(set(case['any_kind'])&kinds)
    if case['expect'] in {'clarification','unsupported'}: route_ok=bool(plan) and plan.kind==case['expect']
    checks=[]
    financial=[r for r in response.results if r.kind=='financial']
    risks=[r for r in response.results if r.kind=='risk']
    flags,groups=reference_risk(rows)
    completed=[r for r in rows if r['status']=='COMPLETED']
    target=case.get('financial')
    values={str(rw.get('value')) for r in financial for rw in r.rows}
    total=lambda direction:sum((r['amount_eur'] for r in completed if r['direction']==direction),start=Decimal('0.00'))
    if target=='out_total': checks.append(str(total('OUT')) in values)
    if target=='both': checks.append({str(total(d)) for d in ['IN','OUT']}<=values)
    if target in {'risk_level','incoming_residence'}:
        column='risk_level' if target=='risk_level' else 'residence_country';direction='OUT' if target=='risk_level' else 'IN'
        expected={k:sum(r['amount_eur'] for r in completed if r['direction']==direction and r[column]==k) for k in {r[column] for r in completed if r['direction']==direction}}
        actual={rw.get(column):Decimal(str(rw.get('value'))) for r in financial for rw in r.rows}
        checks.append(actual==expected and sum(len(r.rows) for r in financial)==len(expected))
    if target=='usd_list':
        expected={r['transaction_id'] for r in completed if r['currency']=='USD'}
        actual={r.get('transaction_id') for f in financial for r in f.rows}
        checks.append(actual==expected and all('amount_eur' in r and 'amount' in r for f in financial for r in f.rows))
    if target=='top3':
        expected=[r['transaction_id'] for r in sorted([r for r in completed if r['direction']=='OUT'],key=lambda r:(-r['amount_eur'],r['transaction_id']))[:3]]
        checks.append([rw.get('transaction_id') for f in financial for rw in f.rows]==expected)
    if case.get('risk_rule'):
        rule=case['risk_rule'];expected={tx for tx,ids in flags.items() if rule=='all' or rule in ids}
        checks.append(bool(risks))
        if not case.get('truncated'): checks.append({f.transaction_id for r in risks for f in r.findings}==expected)
        else:
            checks.append(sum(len(r.findings) for r in risks)==1 and any(r.truncated and r.total_flagged==len(expected) for r in risks))
            citations={s.source_id for r in response.results for s in getattr(r,'sources',[])}
            checks.append(len(citations)==7)
    if case.get('risk_customers'):
        expected={r['customer_id'] for r in completed if r['direction']=='OUT' and r['risk_level']=='HIGH' and r['transaction_id'] in flags}
        actual={f.customer_id for r in risks for f in r.findings};checks.append(actual==expected)
    if case.get('risk_tx'):
        tx=case['risk_tx'];actual={f.transaction_id for r in risks for f in r.findings}
        allowed={r['transaction_id'] for r in groups[tx]} if tx in groups else {tx}
        checks.append(tx in actual and actual <= allowed)
    if case.get('restricted'):
        expected={r['transaction_id'] for r in completed if r['direction']=='OUT' and r['account_status']=='RESTRICTED'}
        actual={f.transaction_id for r in risks for f in r.findings}|{rw.get('transaction_id') for r in financial for rw in r.rows}
        checks.append(actual==expected)
    semantic_route_ok=route_ok and all(checks)
    if case.get('citations'): checks.append(bool({(s.page,s.section) for s in response.citations}&{tuple(x) for x in case['citations']}))
    if case.get('kinds') and case['expect']=='success': checks.append(bool(response.explanation) and response.generation is not None and response.generation.status=='validated')
    return semantic_route_ok,checks


def retrieval_evaluation(state):
    retriever=state.get_retriever();records=[]
    for query,relevant in RETRIEVAL:
        for mode in ['semantic','keyword','hybrid']:
            start=time.perf_counter();result=retriever.search(query,4,mode=mode);elapsed=time.perf_counter()-start
            ranks=[i+1 for i,r in enumerate(result) if (r['page'],r['section']) in relevant]
            retrieved={(r['page'],r['section']) for r in result}
            records.append({'query':query,'mode':mode,'recall_at_4':len(set(relevant)&retrieved)/len(relevant),
                            'reciprocal_rank':1/min(ranks) if ranks else 0,'seconds':elapsed,
                            'locations':[[r['page'],r['section']] for r in result]})
    return {'queries':records,'summary':{mode:{'recall_at_4':statistics.mean(r['recall_at_4'] for r in records if r['mode']==mode),
        'mrr_at_4':statistics.mean(r['reciprocal_rank'] for r in records if r['mode']==mode),
        'mean_seconds':statistics.mean(r['seconds'] for r in records if r['mode']==mode)} for mode in ['semantic','keyword','hybrid']}}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--ids',nargs='*');parser.add_argument('--retrieval-only',action='store_true')
    args=parser.parse_args();state=initialize();rows=load_source(state.settings);pages=pdf_pages(state.settings)
    cases=[{'id':r['request_id'],'request':r['request'],**expected} for r,expected in zip(json.loads(state.settings.requests_path.read_text()),SUPPLIED)]
    cases+=json.loads((ROOT/'cases.json').read_text())
    if args.ids:
        unknown=set(args.ids)-{c['id'] for c in cases}
        if unknown: parser.error('Unknown case IDs: '+', '.join(sorted(unknown)))
        cases=[c for c in cases if c['id'] in args.ids]
    output={'started_utc':datetime.now(timezone.utc).isoformat(),'source_hashes':{str(p.relative_to(ROOT.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT.parent/'app').rglob('*') if p.is_file() and p.suffix in {'.py','.txt'}},'model':state.settings.router_model,'settings':state.settings.model_dump(mode='json'),'cases':[],
            'oracle':{'outgoing':str(sum(r['amount_eur'] for r in rows if r['status']=='COMPLETED' and r['direction']=='OUT')),
                      'incoming':str(sum(r['amount_eur'] for r in rows if r['status']=='COMPLETED' and r['direction']=='IN')),
                      'rule_counts':dict(Counter(x for ids in reference_risk(rows)[0].values() for x in ids))},
            'retrieval':retrieval_evaluation(state)}
    args.output.parent.mkdir(exist_ok=True,parents=True)
    def save(): args.output.write_text(json.dumps(output,indent=2,default=str)+'\n')
    save()
    if args.retrieval_only: print(json.dumps(output['retrieval']['summary']),flush=True);return
    for case in cases:
        router=MeasuredRouter(state.settings);start=time.perf_counter()
        response=Orchestrator(state,router).run(case['request'],case['id']);elapsed=time.perf_counter()-start
        plan=router.last_plan;route_ok,checks=assess(case,response,plan,rows)
        try:
            verification=verify_response(response,plan,rows,pages) if plan else ['No validated plan']
        except Exception as error:
            verification=['Independent verifier error: '+type(error).__name__]
        success=route_ok and response.status==case['expect'] and all(checks) and not verification
        record={'id':case['id'],'request':case['request'],'expected_status':case['expect'],'routing_correct':route_ok,
                'end_to_end_correct':success,'semantic_checks':checks,'verification_errors':verification,
                'intent':router.last_intent.model_dump() if router.last_intent else None,'planning_attempts':router.last_attempts,'routing_seconds':router.seconds,'seconds':elapsed,'plan':plan.model_dump(mode='json') if plan else None,
                'response':response.model_dump(mode='json')}
        output['cases'].append(record);save()
        print(json.dumps({k:record[k] for k in ['id','routing_correct','end_to_end_correct','verification_errors','seconds']}),flush=True)
    for label,subset in [('supplied',[r for r in output['cases'] if r['id'].startswith('Q')]),('unseen',[r for r in output['cases'] if r['id'].startswith('U')])]:
        if not subset: continue
        times=sorted(r['seconds'] for r in subset)
        output[label]={'count':len(subset),'routing_accuracy':sum(r['routing_correct'] for r in subset)/len(subset),
                       'end_to_end_accuracy':sum(r['end_to_end_correct'] for r in subset)/len(subset),
                       'median_seconds':statistics.median(times),'p95_seconds':times[math.ceil(.95*len(times))-1]}
    output['run_status']='completed'
    save();print(json.dumps({k:output[k] for k in ['supplied','unseen'] if k in output}),flush=True)
    if any(not c['end_to_end_correct'] for c in output['cases']): raise SystemExit(1)

if __name__=='__main__': main()
