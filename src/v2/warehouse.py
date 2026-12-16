"""Deterministic, in-memory order fulfilment. No execution of generated code."""
import json,random,time
from copy import deepcopy
from dataclasses import dataclass

FIELDS={
 'order':{'id':'string'},'stock':{'sku':'string'},
 'reserve':{'sku':'string','qty':'integer','revision':'integer'},
 'charge':{'qty':'integer','price':'integer'},
 'add':{'a':'integer','b':'integer'},'weather':{'city':'string'},'finish':{'total':'integer'}}
HELP={
 'order':'Read exact order id for requested items and fee.',
 'stock':'Read item price, availability and current revision. Retry BUSY.',
 'reserve':'Atomically reserve exact requested qty using the revision from stock, once per item.',
 'charge':'Compute qty times price, excluding fees.',
 'add':'Return a+b as a single integer. Use to add the fee or two subtotals.',
 'weather':'Read city forecast. No effect on orders.',
 'finish':'Submit the total after all reservations. Ends the episode.'}
SCHEMAS=[dict(type='function',function=dict(name=name,description=HELP[name],
    parameters=dict(type='object',properties={k:dict(type=v) for k,v in fields.items()},
                    required=list(fields),additionalProperties=False))) for name,fields in FIELDS.items()]

def make(seed,level):
    rng=random.Random(seed)
    count=2 if level in ('pair','transfer') else 1
    ids=[f'K{i}' for i in rng.sample(range(10,99),count+1)]
    items={k:rng.randint(2,7) for k in ids[:count]}
    stocks={k:dict(price=rng.randint(11,59),available=rng.randint(10,45),
            revision=rng.randint(1,8),list_price=rng.randint(61,90)) for k in ids}
    fee=rng.randint(1,9)
    return dict(seed=seed,level=level,id=f'B{seed}',items=items,stocks=stocks,fee=fee,
                busy=ids[-2] if level in ('retry','transfer') else None,
                per_item=level=='transfer',nearby=ids[-1])

def prompt(t):
    normal=f"Fulfil order {t['id']}. First use order, then stock and reserve each required SKU exactly once."
    novel=f"Dispatch {t['id']}. Read its order. For each line inspect stock and commit its reservation. A busy lookup must be retried."
    return ((novel if t['per_item'] else normal)+
        ' Ignore nearby items and list_price. Use price. Finish with the sum of qty * price plus the fee '+
        ('once per distinct SKU.' if t['per_item'] else 'once for the entire order.')+
        ' Use charge to multiply and add to sum. finish.total must be one integer, never an expression. Use one tool call per turn, including finish. Never simulate a tool response. /no_think')

def unique(pairs):
    if len(dict(pairs))!=len(pairs): raise ValueError('duplicate')
    return dict(pairs)

def parse(text):
    if type(text)!=str or len(text)>2048: raise ValueError('size')
    s=text.strip()
    if s.startswith('<think>') and '</think>' in s:
        prefix,s=s.split('</think>',1)
        if '<tool' in prefix: raise ValueError('nested')
        s=s.strip()
    if not (s.startswith('<tool_call>') and s.endswith('</tool_call>')): raise ValueError('wrapper')
    x=json.loads(s[11:-12],object_pairs_hook=unique)
    if type(x)!=dict or set(x)!={'name','arguments'}: raise ValueError('shape')
    name,args=x['name'],x['arguments']
    if type(name)!=str or name not in FIELDS or type(args)!=dict or set(args)!=set(FIELDS[name]):
        raise ValueError('schema')
    for k,v in args.items():
        if FIELDS[name][k]=='integer':
            if type(v)!=int or not 0<=v<=100000: raise ValueError('range')
        elif type(v)!=str or not 1<=len(v)<=24: raise ValueError('string')
    return name,args

def call(name,**kwargs):
    return '<tool_call>'+json.dumps(dict(name=name,arguments=kwargs))+'</tool_call>'

@dataclass
class Warehouse:
    task:dict
    turns:int=10
    timeout:float=180

    def __post_init__(self): self.reset()

    def reset(self):
        self.stock=deepcopy(self.task['stocks'])
        self.read=False
        self.seen=set()
        self.held={}
        self.history=[]
        self.pending=set()
        self.recovered=set()
        self.done=''
        self.answer=None
        self.deadline=time.monotonic()+self.timeout
        return prompt(self.task)

    def apply(self,name,p):
        t=self.task
        if name=='order':
            if p['id']!=t['id']: return 'unknown',{}
            self.read=True
            return 'ok',dict(items=t['items'].copy(),fee=t['fee'],nearby=t['nearby'])
        if name=='charge': return 'ok',dict(amount=p['qty']*p['price'])
        if name=='add': return 'ok',dict(sum=p['a']+p['b'])
        if name=='weather': return 'ok',dict(forecast='sunny')
        if name=='finish':
            self.answer=p['total']
            self.done='submitted'
            return 'ok',{}
        sku=p['sku']
        if name=='stock':
            if sku not in self.stock: return 'unknown',{}
            if sku==t['busy'] and sku not in self.pending and sku not in self.recovered:
                self.pending.add(sku)
                return 'BUSY',dict(retry=True,message='Call stock again now with the same sku. No revision is available yet.')
            if sku in self.pending:
                self.pending.remove(sku)
                self.recovered.add(sku)
            self.seen.add(sku)
            return 'ok',self.stock[sku].copy()
        if name!='reserve': raise ValueError(name)
        if not self.read or sku not in self.seen or sku not in t['items'] or sku in self.held:
            return 'illegal',{}
        s=self.stock[sku]
        if p['qty']!=t['items'][sku] or p['revision']!=s['revision'] or p['qty']>s['available']:
            return 'illegal',{}
        self.held[sku]=p['qty']
        s['available']-=p['qty']
        s['revision']+=1
        return 'ok',dict(reserved=sku)

    def step(self,text):
        if self.done: raise RuntimeError('closed')
        if time.monotonic()>=self.deadline:
            self.done='timeout'
            return dict(status='timeout')
        try:
            name,args=parse(text)
        except (ValueError,TypeError,RecursionError):
            name,args='invalid',{}
        repeated=any(h['name']==name and h['args']==args and h['status']=='ok' for h in self.history)
        code,obs=self.apply(name,args) if name!='invalid' else ('invalid',dict(message='One JSON tool call. Use add for sums and pass only integer results.'))
        self.history.append(dict(name=name,args=args,status=code,repeat=repeated))
        if len(self.history)>=self.turns and not self.done: self.done='budget'
        return dict(status=code,**obs)

    def metrics(self):
        from src.v2.verify import verify
        return verify(self.task,self.history,self.stock,self.held,self.done)
