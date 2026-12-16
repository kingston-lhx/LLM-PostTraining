"""Validate raw tokens against environment events and the attention boundary."""
from src.v2.rollout import initial,observation
from src.v2.warehouse import Warehouse

def check(r,t,tok,cfg):
    ids,mask=r['ids'],r['mask']
    p=initial(tok,t)
    assert ids[:len(p)]==p and len(ids)==len(mask)<=cfg['context']
    assert not any(mask[:len(p)]) and sum(mask)==r['metrics']['generated']
    pos=len(p)
    env=Warehouse(t,cfg['turns'],cfg['timeout_s'])
    for j,event in enumerate(r['trace']):
        n=event['tokens']
        assert 0<n<=cfg['action_tokens'] and mask[pos:pos+n]==[1]*n
        x=ids[pos:pos+n]
        pos+=n
        if x[-1]!=tok.eos_token_id:
            assert event['obs']=={'status':'truncated'} and j==len(r['trace'])-1
            assert tok.decode(x,skip_special_tokens=False)==event['text']
            env.done='truncated'
            continue
        assert tok.decode(x[:-1],skip_special_tokens=False)==event['text']
        if event['obs']=={'status':'timeout'}:
            assert j==len(r['trace'])-1
            env.done='timeout'
            continue
        assert env.step(event['text'])==event['obs']
        if not env.done:
            y=observation(tok,event['obs'])
            if pos+len(y)<=cfg['context']:
                assert ids[pos:pos+len(y)]==y and mask[pos:pos+len(y)]==[0]*len(y)
                pos+=len(y)
    assert pos==len(ids) and r['events']==env.history
    if not env.done and r['reason']=='tokens': env.done='tokens'
    assert env.done==r['reason'] and env.done
    assert all(r['metrics'][k]==v for k,v in env.metrics().items())
