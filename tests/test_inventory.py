import pytest
from src.agent.env import Env,arithmetic,final
from evaluation.benchmark import pass_k
from evaluation.formal import sampled

def test_episode():
    e=Env(4)
    assert 'units' in e.step('{"op":"lookup","value":"P4"}')
    e.step({'op':'calc','value':'13*55+2'})
    e.step(final('FINAL: '+str(e.data['gold'])))
    assert e.metrics()['score']==1
    with pytest.raises(RuntimeError): e.step({})
    e.reset(5)
    assert not e.history and not e.found
    assert e.step('bad')=='invalid'
    for _ in range(4): e.step({'op':'lookup','value':'P5'})
    assert e.reason=='max_turns' and e.metrics()['score']<0
    t=Env(6,-1)
    assert t.step({'final':t.data['gold']})=='timeout' and not t.metrics()['success']

def test_bounds():
    assert arithmetic('(20+3)*5//2')==57
    for expr in ['open(1)','2**100','9'*65,'1//0','1000000*1000000','True','[1]']:
        assert Env(1).step({'op':'python','value':expr})=='invalid'

def test_cost():
    events=[dict(step=1,uid=list('aaaabbbbccccdddd'),length=[3]*16,acc=[1,0,1,0]*3+[0]*4,reward=[0]*16),
            dict(step=1,selected=list('aaaabbbb'))]
    d=sampled(events)[1]
    assert (d['overflow'],d['active'],d['discarded'],d['generated'])==(1,.75,24,48)
    assert pass_k(4,2,2)==pytest.approx(5/6)

def test_mask_replay():
    from src.agent.env import replay,task
    class Tok:
        def decode(self,ids):
            return {1:'<think><tool_call>{"name":"inventory","arguments":{"op":"lookup","value":"P4"}}</tool_call><|im_end|>',
                    3:'FINAL: '+str(task(4)['gold'])}[ids[0]]
    e,a=replay(4,[1,2,3],[1,0,1],Tok())
    assert len(a)==2 and e.metrics()['success']==1 and e.metrics()['valid']==1
