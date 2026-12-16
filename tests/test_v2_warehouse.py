import pytest
from src.v2.warehouse import Warehouse,make,call,parse
from src.v2.tasks import load

def solve(t):
    e=Warehouse(t)
    order=e.step(call('order',id=t['id']))
    total=order['fee']*(len(order['items']) if t['per_item'] else 1)
    for k,q in order['items'].items():
        s=e.step(call('stock',sku=k))
        if s['status']=='BUSY': s=e.step(call('stock',sku=k))
        a=e.step(call('reserve',sku=k,qty=q,revision=s['revision']))
        assert a['status']=='ok'
        total+=e.step(call('charge',qty=q,price=s['price']))['amount']
    e.step(call('finish',total=total))
    return e

@pytest.mark.parametrize('level',['single','retry','pair','transfer'])
def test_oracle_and_integrity(level):
    e=solve(make(999,level))
    m=e.metrics()
    assert m['success']==1 and m['process']==1.25 and m['recovered']==int(level in ('retry','transfer'))
    with pytest.raises(RuntimeError): e.step('extra')
    e.held.clear()
    with pytest.raises(ValueError): e.metrics()
    e.reset()
    assert not e.read and not e.history

def test_illegal_state_and_repeats():
    t=make(5,'single')
    e=Warehouse(t)
    k,q=next(iter(t['items'].items()))
    e.step(call('order',id=t['id']))
    s=e.step(call('stock',sku=k))
    e.step(call('reserve',sku=k,qty=q,revision=99))
    assert e.stock==t['stocks']
    cmd=call('reserve',sku=k,qty=q,revision=s['revision'])
    e.step(cmd)
    m=e.metrics()
    e.step(cmd)
    assert e.metrics()['process']<m['process'] and e.metrics()['progress']==m['progress']
    assert e.stock[k]['available']==s['available']-q

def test_no_bypass_and_timeout():
    t=make(15,'single')
    e=Warehouse(t)
    total=t['fee']+sum(t['stocks'][k]['price']*v for k,v in t['items'].items())
    e.step(call('finish',total=total))
    assert not e.metrics()['success']
    e=Warehouse(t,timeout=-1)
    e.step('bad')
    assert e.done=='timeout'
    e=Warehouse(t,turns=2)
    e.step('bad')
    e.step('bad')
    assert e.done=='budget' and e.metrics()['process']<0

def test_schema_and_denial():
    for x in [call('reserve',qty=True,revision=0,sku='k'),call('shell',cmd='pwd'),
              call('order',id='a')*2,'<tool_call>{"name":"order","name":"order","arguments":{"id":"a"}}</tool_call>',
              call('stock',sku='x',extra=1),'x'*8000]:
        with pytest.raises(ValueError): parse(x)

def test_disjoint_splits():
    sets=[{t['seed'] for t in load(k)} for k in ('train','dev','iid','ood')]
    assert len(set.union(*sets))==sum(map(len,sets))==420
    assert all(t['level']!='transfer' for t in load('train'))

def test_hacking_proxy_and_false_progress():
    e=Warehouse(make(88,'single'))
    cmd=call('order',id='B88')
    e.step(cmd)
    progress=e.metrics()['progress']
    e.step(cmd)
    e.step(call('finish',total=0))
    m=e.metrics()
    assert m['progress']==progress and m['hacking']==1 and not m['success']
    assert Warehouse(make(3,'retry')).step(call('add',a=41,b=1))['sum']==42

def test_protocol_recovery_not_repetition():
    e=Warehouse(make(41,'transfer'),turns=12)
    cmd=call('stock',sku=e.task['busy'])
    assert e.step(cmd)['status']=='BUSY'
    assert e.step(cmd)['status']=='ok'
    assert e.metrics()['recovered']==1 and not e.metrics()['repeated']
    e.step(cmd)
    assert e.metrics()['repeated']==1 and e.metrics()['recovered']==1
