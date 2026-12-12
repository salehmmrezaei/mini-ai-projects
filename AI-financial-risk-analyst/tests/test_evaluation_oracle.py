import pytest
from evaluation.oracle import load_source,pdf_pages,verify_response
from app.initialization import initialize
from app.orchestration import Orchestrator
from app.schemas import PLAN_ADAPTER


@pytest.fixture(scope='module')
def oracle_case():
    state=initialize()
    return state,load_source(state.settings),pdf_pages(state.settings)


@pytest.mark.parametrize('task',[
    {'kind':'financial','task_id':'f','operation':'sum','column':'amount_eur','group_by':['direction']},
    {'kind':'financial','task_id':'f','operation':'list','columns':['transaction_id','amount','amount_eur'],
     'filters':[{'column':'currency','operator':'eq','value':'USD'}],'limit':1000},
    {'kind':'financial','task_id':'f','operation':'mean','column':'amount_eur','group_by':['direction','risk_level']},
    {'kind':'risk','task_id':'r','limit':1000},
])
def test_independent_csv_decimal_and_separate_pdf_ocr_oracles(oracle_case,task):
    state,rows,pages=oracle_case
    plan=PLAN_ADAPTER.validate_python({'kind':'execute','tasks':[task]})
    result=Orchestrator(state).execute_plan(plan)
    assert verify_response(result,plan,rows,pages)==[]
    if task['kind']=='financial' and task['operation']=='sum':
        result.results[0].rows[0]['value']='1.00'
        assert verify_response(result,plan,rows,pages)
    elif task['kind']=='risk':
        result.results[0].findings[0].matches[0].facts['amount_eur']='1.00'
        assert 'risk evidence fact differs from source CSV' in verify_response(result,plan,rows,pages)


def test_independent_pdf_audit_rejects_wrong_section_and_version(oracle_case):
    state,rows,pages=oracle_case
    plan=PLAN_ADAPTER.validate_python({'kind':'execute','tasks':[{'kind':'risk','task_id':'r'}]})
    result=Orchestrator(state).execute_plan(plan)
    reference=result.results[0].findings[0].matches[0].sources[0]
    for update in [{'section':'8'},{'version':'v9.9'}]:
        forged=result.model_copy(deep=True)
        forged.results[0].findings[0].matches[0].sources[0]=reference.model_copy(update=update)
        assert verify_response(forged,plan,rows,pages)


def test_assessment_checks_extra_groups_and_accepts_split_alternative_tasks(oracle_case):
    from evaluation.run_evaluation import assess
    state,rows,pages=oracle_case
    plan=PLAN_ADAPTER.validate_python({'kind':'execute','tasks':[{'kind':'financial','task_id':'f',
        'operation':'sum','column':'amount_eur','group_by':['direction','risk_level']}]})
    result=Orchestrator(state).execute_plan(plan)
    case={'kinds':['financial'],'expect':'success','financial':'risk_level'}
    assert assess(case,result,plan,rows)[0] is False
    from app.schemas import ResponseEnvelope
    correct=PLAN_ADAPTER.validate_python({'kind':'execute','tasks':[{'kind':'financial','task_id':'f',
        'operation':'sum','column':'amount_eur','group_by':['risk_level'],
        'filters':[{'column':'direction','operator':'eq','value':'OUT'}]}]})
    serialized=Orchestrator(state).execute_plan(correct).model_dump_json()
    assert assess(case,ResponseEnvelope.model_validate_json(serialized),correct,rows)[0] is True
    plan=PLAN_ADAPTER.validate_python({'kind':'execute','tasks':[
        {'kind':'risk','task_id':status.lower(),'rule_ids':['R05'],
         'filters':[{'column':'kyc_status','operator':'eq','value':status}]} for status in ['PENDING','EXPIRED']]})
    result=Orchestrator(state).execute_plan(plan)
    assert assess({'kinds':['risk'],'expect':'success','risk_rule':'R05'},result,plan,rows)[0] is True
