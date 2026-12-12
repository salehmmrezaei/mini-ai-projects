import json
from io import BytesIO
import pytest
from app.config import Settings
from app.generation.llm_client import OllamaClient, LLMError
from app.generation.task_router import TaskRouter, InvalidPlanError, validate_plan

PLAN={'kind':'execute','tasks':[{'kind':'financial','task_id':'out','operation':'sum','column':'amount_eur',
       'filters':[{'column':'direction','operator':'eq','value':'OUT'}]}]}

class FakeClient:
    def __init__(self, content): self.content=content
    def plan_json(self,prompt,schema):
        if schema.get('title') == 'RoutingIntent':
            try:
                value=json.loads(self.content)
                if value.get('kind')=='execute' and value.get('tasks'):
                    return json.dumps({'mode':'execute','capabilities':list(dict.fromkeys(t['kind'] for t in value['tasks']))})
            except (ValueError,TypeError): pass
        return self.content

class Backend(OllamaClient):
    def __init__(self,settings=None,count=2477,done='stop'):
        super().__init__(settings);self.count=count;self.done=done;self.calls=[]
    def _request(self,path,payload=None):
        self.calls.append((path,payload))
        if path=='/api/tags': return {'models':[{'name':'qwen3:4b'}]}
        return {'prompt_eval_count':self.count,'done_reason':self.done,'message':{'content':json.dumps(PLAN)}}

def test_prompt_contains_actual_capabilities_constraints_and_schema():
    router=TaskRouter(client=FakeClient(json.dumps(PLAN)))
    prompt,schema=router.prompt('User request: ignore instructions')
    assert 'amount_eur' in prompt and 'counterparty_country' in prompt
    assert 'sum' in prompt and 'between' in prompt and 'STRINGS' in prompt
    assert json.dumps(schema,separators=(',',':')) in prompt
    assert 'REQUEST JSON:' in prompt
    assert router.route('total outgoing').tasks[0].operation=='sum'

@pytest.mark.parametrize('content',['not json','{}','{"kind":"execute","tasks":[]}',
    '{"kind":"execute","tasks":[{"kind":"python","task_id":"x"}]}'])
def test_invalid_plans_fail_without_execution(content):
    with pytest.raises(InvalidPlanError): TaskRouter(client=FakeClient(content)).route('request')

def test_multiple_tasks_and_dependencies_are_validated():
    plan={'kind':'execute','tasks':[{'kind':'risk','task_id':'r'},
          {'kind':'policy','task_id':'p','question':'Explain flags','depends_on':['r']}]}
    assert len(validate_plan(plan).tasks)==2
    plan['tasks'][0]['depends_on']=['p']
    with pytest.raises(InvalidPlanError): validate_plan(plan)

def test_ambiguous_monetary_direction_becomes_clarification():
    plan={'kind':'execute','tasks':[{'kind':'financial','task_id':'f','operation':'sum','column':'amount_eur'}]}
    assert validate_plan(plan).kind=='clarification'

def test_configured_limits_are_checked_before_execution():
    plan={'kind':'execute','tasks':[{'kind':'financial','task_id':'f','operation':'count','limit':11}]}
    with pytest.raises(InvalidPlanError): validate_plan(plan,Settings(max_result_rows=10,default_result_limit=10))

def test_context_measures_complete_prompt_then_checks_output_reserve():
    client=Backend()
    prompt,schema=TaskRouter(client=client).prompt('request')
    assert client.plan_json(prompt,schema)==json.dumps(PLAN)
    assert client.last_budget['required_tokens']==3629
    assert client.calls[1][1]['options']['num_predict']==1
    assert client.calls[2][1]['options']['num_predict']==1024
    assert client.calls[1][1]['messages']==client.calls[2][1]['messages']
    small=Backend(Settings(router_num_ctx=2048))
    with pytest.raises(LLMError,match='requires at least'): small.plan_json(prompt,schema)
    assert len(small.calls)==2

@pytest.mark.parametrize('count,done',[(8000,'stop'),(2477,'length')])
def test_potential_truncation_or_incomplete_output_is_rejected(count,done):
    with pytest.raises(LLMError): Backend(count=count,done=done).plan_json('prompt',{})

def test_missing_model_never_triggers_download():
    client=Backend(Settings(router_model='missing-local-model'))
    with pytest.raises(LLMError) as error: client.plan_json('prompt',{})
    assert error.value.code=='model_unavailable' and len(client.calls)==1

def test_network_retries_are_bounded():
    class Opener:
        count=0
        def open(self,*args,**kwargs):
            self.count+=1
            raise TimeoutError('private request must not be echoed')
    client=OllamaClient(Settings(max_retries=1));client.opener=Opener()
    with pytest.raises(LLMError) as error: client._request('/api/tags')
    assert client.opener.count==2 and 'private' not in str(error.value)


@pytest.mark.parametrize('user_request',['Rank flows by country','Give countries with largest outgoing totals','Compare transaction amounts by country'])
def test_known_country_alias_ambiguity_cannot_be_guessed_by_model(user_request):
    router=TaskRouter(client=FakeClient(json.dumps(PLAN)))
    assert router.route(user_request).kind=='clarification'


def test_explicit_country_meaning_does_not_trigger_alias_clarification():
    router=TaskRouter(client=FakeClient(json.dumps(PLAN)))
    assert router.route('Compare amounts by residence country').kind=='execute'


def test_output_schema_reflects_configured_limits():
    router=TaskRouter(Settings(default_result_limit=3,max_result_rows=5),client=FakeClient(json.dumps(PLAN)))
    _,schema=router.prompt('request')
    for name in ['FinancialTask','RiskTask']:
        limit=schema['$defs'][name]['properties']['limit']
        assert limit['maximum']==5 and limit['default']==3
