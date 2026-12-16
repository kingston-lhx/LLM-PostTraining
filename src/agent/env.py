"""One hidden inventory record per episode. No eval, subprocess or I/O."""
import ast,json,operator,random,re,time
OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,
     ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod}

def arithmetic(expr):
    if type(expr)!=str or not 0<len(expr)<=64 or not re.fullmatch(r'[0-9 ()+*/%-]+',expr):
        raise ValueError('expression')
    tree=ast.parse(expr.strip(),mode='eval')
    if len(list(ast.walk(tree)))>32: raise ValueError('complexity')
    def walk(n):
        if isinstance(n,ast.Constant) and type(n.value)==int:
            x=n.value
        elif isinstance(n,ast.BinOp) and type(n.op) in OPS:
            x=OPS[type(n.op)](walk(n.left),walk(n.right))
        else: raise ValueError('syntax')
        if abs(x)>10**9: raise ValueError('range')
        return x
    return walk(tree.body)

def task(seed):
    rng=random.Random(seed)
    sku=f'P{seed}'
    units=rng.randrange(12,98)
    price=rng.randrange(13,99)
    fee=rng.randrange(1,30)
    query=(f'Look up {sku} using inventory with op=lookup and value={sku}. '
           f'Compute units * price + {fee}. You may use op=calc with the arithmetic expression as value. '
           'Call one tool at a time. Finish with FINAL: followed by only the integer.')
    return dict(sku=sku,units=units,price=price,query=query,gold=units*price+fee)

class Env:
    def __init__(self,seed,timeout=180):
        self.timeout=timeout
        self.reset(seed)

    def reset(self,seed):
        self.data=task(seed)
        self.deadline=time.monotonic()+self.timeout
        self.history=[]
        self.done=False
        self.found=False
        self.reason=''
        self.answer=None
        return self.data['query']

    def step(self,action):
        if self.done: raise RuntimeError('terminated')
        if time.monotonic()>=self.deadline:
            self.done=True
            self.reason='timeout'
            return 'timeout'
        result='invalid'
        try:
            if isinstance(action,str):
                if len(action)>256: raise ValueError
                action=json.loads(action)
            if type(action)!=dict: raise ValueError
            if set(action)=={'final'} and type(action['final'])==int:
                self.answer=action['final']
                self.done=True
                self.reason='final'
                result='submitted'
            elif set(action)=={'op','value'} and type(action['value'])==str:
                op,v=action['op'],action['value']
                if op=='lookup' and v==self.data['sku']:
                    self.found=True
                    result=json.dumps({k:self.data[k] for k in ['units','price']})
                elif op in ('calc','python'):
                    result=str(arithmetic(v))
        except (ValueError,SyntaxError,ArithmeticError,TypeError):
            pass
        self.history.append((action,result))
        if len(self.history)>=5 and not self.done:
            self.done=True
            self.reason='max_turns'
        return result

    def metrics(self):
        calls=[a for a,r in self.history if r!='submitted']
        invalid=sum(r=='invalid' for _,r in self.history)
        repeats=sum(a in calls[:i] for i,a in enumerate(calls))
        correct=int(self.answer==self.data['gold'])
        success=int(correct and self.found and self.reason=='final')
        score=(.6*correct+.35*success+.05*int(self.found and not invalid)
               -.1*invalid-.04*repeats-.03*max(0,len(calls)-2))
        return dict(score=score,success=success,accuracy=correct,calls=len(calls),
                    invalid=invalid,valid=len(calls)-invalid,turns=len(self.history))

def final(text):
    match=re.search(r'FINAL:\s*([0-9]{1,10})\s*$',text.strip())
    return {'final':int(match[1])} if match else {}

def parse_action(text):
    """Read the assistant segment only, tolerating a Qwen thinking prefix."""
    text=text.replace('<|im_end|>','').split('</think>')[-1].strip()
    calls=re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>',text,re.S)
    if not calls: return final(text)
    if len(calls)!=1 or not text.endswith('</tool_call>'): return {}
    try:
        call=json.loads(calls[0])
        args=call['arguments']
        if call['name']=='inventory' and type(args)==dict and set(args)=={'op','value'}:
            return args
    except (TypeError,ValueError,KeyError): pass
    return {}

def replay(seed,ids,mask,tokenizer):
    from itertools import groupby
    env=Env(seed)
    actions=[]
    for is_action,part in groupby(zip(mask,ids,strict=True),key=lambda pair:pair[0]):
        if not is_action: continue
        text=tokenizer.decode([token for _,token in part])
        actions.append(text)
        if not env.done: env.step(parse_action(text))
    return env,actions
