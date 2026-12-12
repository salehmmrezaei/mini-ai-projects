from decimal import Decimal
from app.config import Settings
from app.initialization import initialize
from app.orchestration import Orchestrator
from app.retrieval.vector_store import IndexNotInitializedError


def execute(tasks,state=None):
    return Orchestrator(state or initialize()).execute_plan({'kind':'execute','tasks':tasks})

def test_financial_to_risk_to_exact_policy_workflow_needs_no_index():
    state=initialize()
    state.get_retriever=lambda: (_ for _ in ()).throw(AssertionError('Exact lookup must not load embeddings'))
    result=execute([
        {'kind':'financial','task_id':'f','operation':'sum','column':'amount_eur',
         'filters':[{'column':'direction','operator':'eq','value':'OUT'}]},
        {'kind':'risk','task_id':'r','filters':[{'column':'transaction_id','operator':'eq','value':'T00611'}]},
        {'kind':'policy','task_id':'p','question':'Explain the review','depends_on':['r']},
    ],state)
    assert result.status=='success'
    assert result.results[0].rows[0]['value']==Decimal('659984.27')
    assert result.results[1].findings[0].transaction_id=='T00611'
    assert result.results[2].evidence_status=='exact'
    assert {(s.page,s.section) for s in result.results[2].sources}=={(1,'2'),(2,'4')}
    assert result.explanation is None


def test_invalid_plan_does_not_execute_earlier_valid_tasks(monkeypatch):
    monkeypatch.setattr('app.orchestration.analyze_financial',lambda *a: (_ for _ in ()).throw(AssertionError('executed')))
    result=execute([{'kind':'financial','task_id':'f','operation':'count'},
                    {'kind':'financial','task_id':'bad','operation':'execute'}])
    assert result.status=='invalid_input' and not result.results


def test_failed_dependencies_skip_but_independent_tasks_continue(monkeypatch):
    def fail(*args): raise RuntimeError('confidential raw record')
    monkeypatch.setattr('app.orchestration.evaluate_risk',fail)
    result=execute([{'kind':'risk','task_id':'r'},
                    {'kind':'policy','task_id':'p','question':'why','depends_on':['r']},
                    {'kind':'financial','task_id':'f','operation':'count'}])
    assert result.status=='partial' and [r.task_id for r in result.results]==['f']
    assert any(e.code=='dependency_failed' for e in result.errors)
    assert 'confidential' not in result.model_dump_json()


def test_uninitialized_index_is_execution_failure_not_insufficient_evidence():
    state=initialize()
    class Missing:
        def search(self,*args): raise IndexNotInitializedError('uninitialized')
    state.retriever=Missing()
    result=execute([{'kind':'policy','task_id':'p','question':'policy'}],state)
    assert result.status=='execution_error' and result.errors[0].code=='index_uninitialized'


def test_empty_retrieval_after_initialization_is_insufficient_evidence():
    state=initialize()
    class Empty:
        def search(self,*args): return []
    state.retriever=Empty()
    result=execute([{'kind':'policy','task_id':'p','question':'policy'}],state)
    assert result.status=='insufficient_evidence' and not result.errors


def test_quality_report_and_negative_plan_paths():
    assert execute([{'kind':'data_quality','task_id':'q','source':'transactions'}]).results[0].reports[0].rows_read==615
    orchestrator=Orchestrator(initialize())
    assert orchestrator.execute_plan({'kind':'clarification','question':'Which country?'}).status=='clarification'
    assert orchestrator.execute_plan({'kind':'unsupported','reason':'Cannot invent fraud'}).status=='unsupported'


def test_configured_default_limit_survives_plan_revalidation():
    state=initialize(Settings(default_result_limit=2,max_result_rows=2))
    result=execute([{'kind':'financial','task_id':'f','operation':'list'}],state)
    assert result.status=='success' and len(result.results[0].rows)==2


def test_routing_failure_is_explicit_and_never_executes_tasks():
    from app.generation.llm_client import LLMError
    class BrokenRouter:
        def route(self,request): raise LLMError('llm_unavailable','Local model is unavailable')
    result=Orchestrator(initialize(),BrokenRouter()).run('request')
    assert result.status=='execution_error' and result.errors[0].code=='llm_unavailable'


def test_cli_json_workflow_with_mocked_router(monkeypatch,capsys):
    import json
    from app.main import main
    from app.generation.task_router import TaskRouter,validate_plan
    monkeypatch.setattr(TaskRouter,'route',lambda self,request: validate_plan({'kind':'execute','tasks':[
        {'kind':'financial','task_id':'f','operation':'count'}]}))
    monkeypatch.setattr('app.generation.response_generator.ResponseGenerator.measure', lambda *args: {'prompt_tokens':400,'required_tokens':1040})
    monkeypatch.setattr('app.generation.response_generator.ResponseGenerator.generate', lambda self,context: {'claim_ids':[c.claim_id for c in context.claims]})
    assert main(['count transactions'])==0
    payload=json.loads(capsys.readouterr().out)
    assert payload['results'][0]['rows'][0]['value']==556


def test_cli_initialization_failure_is_structured(monkeypatch,capsys):
    import json
    import app.main as module
    def fail(*a,**k): raise OSError('confidential raw record')
    monkeypatch.setattr(module,'initialize',fail)
    assert module.main(['request'])==1
    output=capsys.readouterr().out
    assert json.loads(output)['status']=='execution_error' and 'confidential' not in output
