"""Post-evaluation checks. No inference and no changes to the frozen tasks."""
import json
from pathlib import Path
from collections import Counter
from src.v2.warehouse import Warehouse,call
from src.v2.tasks import load

def oracle(t):
    env=Warehouse(t,turns=12)
    order=env.step(call('order',id=t['id']))
    total=None
    for sku,q in order['items'].items():
        stock=env.step(call('stock',sku=sku))
        if stock['status']=='BUSY': stock=env.step(call('stock',sku=sku))
        assert env.step(call('reserve',sku=sku,qty=q,revision=stock['revision']))['status']=='ok'
        cost=env.step(call('charge',qty=q,price=stock['price']))['amount']
        if t['per_item'] or total is None:
            cost=env.step(call('add',a=cost,b=order['fee']))['sum']
        total=cost if total is None else env.step(call('add',a=total,b=cost))['sum']
    env.step(call('finish',total=total))
    assert env.metrics()['success']
    return len(env.history)

def main():
    for split in ['iid','ood']:
        print(split,'oracle turns',dict(Counter(oracle(t) for t in load(split))))
        for arm in ['A1','A2','A3','A4']:
            rows=list(map(json.loads,open(Path('outputs/v2/agent_queue')/(arm+'-'+split)/'episodes.jsonl')))
            print(arm,'multiple calls at decision 2',sum(len(r['trace'])>1 and r['trace'][1]['text'].count('<tool_call>')>1 for r in rows),
                'any multiple',sum(any(x['text'].count('<tool_call>')>1 for x in r['trace']) for r in rows),
                'reserved',sum(e['name']=='reserve' and e['status']=='ok' for r in rows for e in r['events']))
if __name__=='__main__': main()
