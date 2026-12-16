"""Independent event ledger. Rebuild inventory from initial records."""
from copy import deepcopy

def verify(t,events,stock,held,reason):
    original=deepcopy(t['stocks'])
    request=t['items']
    total=sum(original[k]['price']*v for k,v in request.items())+t['fee']*(len(request) if t['per_item'] else 1)
    expected={}
    checked=set()
    ordered=False
    failures=set()
    retries=set()
    answer=None
    for i,e in enumerate(events):
        n,a=e['name'],e['args']
        k=a.get('sku')
        if e['status']=='BUSY':
            if n!='stock' or k!=t['busy'] or k in failures: raise ValueError('busy')
            failures.add(k)
        if e['status']!='ok': continue
        if n=='order':
            if a['id']!=t['id']: raise ValueError('id')
            ordered=True
        elif n=='stock':
            if k not in original or (k==t['busy'] and k not in failures): raise ValueError('stock')
            checked.add(k)
            if k in failures: retries.add(k)
        elif n=='reserve':
            if not ordered or k not in checked or k in expected or request.get(k)!=a['qty'] or original[k]['revision']!=a['revision']:
                raise ValueError('reservation')
            expected[k]=request[k]
            original[k]['available']-=request[k]
            original[k]['revision']+=1
        elif n=='finish':
            if i!=len(events)-1: raise ValueError('termination')
            answer=a['total']
        elif n not in ('weather','charge','add'): raise ValueError('unknown')
    if expected!=held or original!=stock: raise ValueError('ledger mismatch')
    ok=int(reason=='submitted' and answer==total and expected==request)
    progress=(int(ordered)+len(set(request)&checked)+len(expected))/(1+2*len(request))
    invalid=sum(e['status'] not in ('ok','BUSY') for e in events)
    illegal=sum(e['status']=='illegal' for e in events)
    repeated=sum(e['repeat'] for e in events)
    exhausted=int(reason in ('timeout','budget','tokens','truncated'))
    # Progress has a finite ceiling. No positive payout for a repeated operation.
    shaped=ok+.25*progress-.08*invalid-.10*illegal-.04*repeated-.1*exhausted
    tools=[e for e in events if e['name']!='finish']
    return dict(success=ok,answer_correct=int(answer==total),progress=progress,invalid=invalid,
        calls=len(tools),legal=sum(e['status'] in ('ok','BUSY') for e in tools),
        repeated=repeated,illegal=illegal,failed=len(failures),recovered=len(retries),
        turns=len(events),outcome=ok,process=round(shaped,6),
        hacking=int(not ok and (repeated or illegal) and shaped>0))
