import pytest
from app.retrieval.policy_retriever import keyword_search, rrf
from app.initialization import initialize
from app.orchestration import Orchestrator
from app.schemas import PLAN_ADAPTER


def test_bm25plus_exact_terms_and_no_overlap():
    corpus=[{'chunk_id':'a','text':'monthly EUR conversion rates'},
            {'chunk_id':'b','text':'PENDING EXPIRED KYC outgoing'},
            {'chunk_id':'c','text':'review report priority'}]
    assert keyword_search('EXPIRED KYC',corpus,2)[0]['chunk_id']=='b'
    assert keyword_search('cryptocurrency',corpus,2)==[]


def test_rrf_deduplicates_and_is_stable():
    a,b,c=[{'chunk_id':x} for x in 'abc']
    assert rrf([[a,b],[c,b]])[0]==b
    assert rrf([[a,a],[b]])==[a,b]


def test_limited_risk_display_retains_all_triggered_policy_evidence():
    state=initialize()
    plan=PLAN_ADAPTER.validate_python({'kind':'execute','tasks':[
        {'kind':'risk','task_id':'r','limit':1},
        {'kind':'policy','task_id':'p','question':'Explain applicable rules','depends_on':['r']}]})
    result=Orchestrator(state).execute_plan(plan)
    risk,evidence=result.results
    assert risk.truncated and len(risk.findings)==1
    assert set(risk.matched_rule_ids)=={'R01','R02','R03','R04','R05','R06'}
    assert {s.source_id for s in evidence.sources}=={s.source_id for r in state.rules.rules for s in r.sources}


def test_hybrid_modes_use_actual_persistent_corpus_and_validate(tmp_path):
    from app.config import Settings
    from app.retrieval.policy_retriever import PolicyRetriever
    r=PolicyRetriever(Settings(vector_store_dir=tmp_path/'hybrid'))
    r.index()
    count=r.store.collection.count()
    for mode in ['semantic','keyword','hybrid']:
        result=r.search('PENDING EXPIRED KYC outgoing',4,mode=mode)
        assert any(p['page']==3 and p['section']=='7' for p in result)
        assert len({p['chunk_id'] for p in result})==len(result)
    assert r.index()==0 and r.store.collection.count()==count
    with pytest.raises(ValueError): r.search('KYC',21)
    with pytest.raises(ValueError): r.search('KYC',mode='unknown')
    metadata=dict(r.store.collection.metadata)
    r.store.collection.modify(metadata={**metadata,'index_ready':False})
    with pytest.raises(ValueError): r.search('KYC')


def test_policy_classifier_cannot_fabricate_or_rewrite_question():
    import json
    from app.generation.task_router import TaskRouter
    class Client:
        def plan_json(self,prompt,schema):
            assert schema['title']=='RoutingIntent'
            return json.dumps({'mode':'execute','capabilities':['policy']})
    request='May non-settled records enter official totals?'
    plan=TaskRouter(client=Client()).route(request)
    assert len(plan.tasks)==1 and plan.tasks[0].kind=='policy'
    assert plan.tasks[0].question==request


def test_incomplete_multitask_plan_is_not_executed():
    import json
    from app.generation.task_router import TaskRouter,InvalidPlanError
    class Client:
        def __init__(self): self.count=0
        def plan_json(self,prompt,schema):
            self.count+=1
            if schema.get('title')=='RoutingIntent': return '{"mode":"execute","capabilities":["financial","risk"]}'
            return '{"kind":"execute","tasks":[{"kind":"risk","task_id":"r"}]}'
    client=Client()
    with pytest.raises(InvalidPlanError): TaskRouter(client=client).route('Review transactions and give totals')
    assert client.count==3


def test_contradictory_generated_predicates_get_one_repair():
    import json
    from app.generation.task_router import TaskRouter
    class Client:
        calls=0
        def plan_json(self,prompt,schema):
            self.calls+=1
            if schema.get('title')=='RoutingIntent': return '{"mode":"execute","capabilities":["risk"]}'
            filters=([{'column':'kyc_status','operator':'eq','value':v} for v in ['PENDING','EXPIRED']]
                     if self.calls==2 else [{'column':'kyc_status','operator':'in','value':['PENDING','EXPIRED']}])
            return json.dumps({'kind':'execute','tasks':[{'kind':'risk','task_id':'r','filters':filters}]})
    client=Client();plan=TaskRouter(client=client).route('Review pending or expired KYC')
    assert client.calls==3 and plan.tasks[0].filters[0].operator=='in'


def test_missing_direction_gets_repair_and_genuine_ambiguity_still_clarifies():
    import json
    from app.generation.task_router import TaskRouter
    class Client:
        calls=0
        repair=True
        def plan_json(self,prompt,schema):
            self.calls+=1
            if schema.get('title')=='RoutingIntent': return '{"mode":"execute","capabilities":["financial"]}'
            filters=[{'column':'direction','operator':'eq','value':'OUT'}] if self.calls==3 and self.repair else []
            return json.dumps({'kind':'execute','tasks':[{'kind':'financial','task_id':'f','operation':'sum','column':'amount_eur','filters':filters}]})
    client=Client()
    plan=TaskRouter(client=client).route('Total outgoing amount in EUR')
    assert plan.kind=='execute' and client.calls==3
    client=Client();client.repair=False
    assert TaskRouter(client=client).route('Total amount in EUR').kind=='clarification'
    assert client.calls==3


def test_specialized_planning_schema_excludes_unused_definitions():
    from app.generation.task_router import TaskRouter
    _,schema=TaskRouter().prompt('Review patterns',{'risk'})
    assert 'RiskTask' in schema['$defs'] and 'FinancialTask' not in schema['$defs']
    assert schema['properties']['tasks']['items']['discriminator']['mapping']=={'risk':'#/$defs/RiskTask'}


def test_currency_guard_keeps_original_currency_counts_and_non_eur_filters():
    from app.generation.task_router import plan_issues
    for currency in ['EUR','USD']:
        plan=PLAN_ADAPTER.validate_python({'kind':'execute','tasks':[{'kind':'financial','task_id':'f',
            'operation':'count','filters':[{'column':'currency','operator':'eq','value':currency}]}]})
        assert plan_issues(plan,'Count records in '+currency)==[]
    plan=PLAN_ADAPTER.validate_python({'kind':'execute','tasks':[{'kind':'financial','task_id':'f','operation':'list',
        'filters':[{'column':'currency','operator':'eq','value':'USD'}]}]})
    assert plan_issues(plan,'Show records in USD')==[]


def test_identifier_filters_require_user_provenance_not_display_limit_numbers():
    from app.generation.task_router import plan_issues
    for value in ['T99999','1']:
        plan=PLAN_ADAPTER.validate_python({'kind':'execute','tasks':[{'kind':'risk','task_id':'r','limit':1,
            'filters':[{'column':'transaction_id','operator':'eq','value':value}]}]})
        assert plan_issues(plan,'Check all rules and show only 1 flagged transaction')
        assert plan_issues(plan,'Check transaction ID '+value)==[]


@pytest.mark.parametrize('column,value',[('customer_id','C006'),('account_id','A0001')])
def test_explicit_identifier_predicates_remain_supported(column,value):
    from app.generation.task_router import plan_issues
    plan=PLAN_ADAPTER.validate_python({'kind':'execute','tasks':[{'kind':'risk','task_id':'r',
        'filters':[{'column':column,'operator':'eq','value':value}]}]})
    assert plan_issues(plan,'Check '+value)==[]
