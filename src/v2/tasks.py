from pathlib import Path
import hashlib,json,yaml
from src.v2.warehouse import make,SCHEMAS,prompt

ROOT=Path('data/v2')
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def load(split):
    if split not in ('train','dev','iid','ood'): raise ValueError(split)
    p=ROOT/(split+'.jsonl')
    meta=json.loads((ROOT/'protocol_v2.json').read_text())
    for key in ('schemas_v2.json','prompts_v2.json'):
        if digest(ROOT/key)!=meta[key]: raise ValueError('protocol drift')
    if json.loads((ROOT/'schemas_v2.json').read_text())!=SCHEMAS: raise ValueError('schema drift')
    if json.loads((ROOT/'prompts_v2.json').read_text())!=[prompt(make(0,l)) for l in ('single','transfer')]:
        raise ValueError('prompt drift')
    if digest(p)!=meta[p.name]: raise ValueError('split drift')
    return list(map(json.loads,p.open()))

def freeze():
    cfg=yaml.safe_load(Path('configs/v2.yaml').read_text())
    seeds=set()
    instances=set()
    hashes={}
    for split,(seed,n) in cfg['splits'].items():
        rows=[]
        for i in range(n):
            t=make(seed+i,'transfer' if split=='ood' else ('single','retry','pair')[i%3])
            key=tuple(sorted((k,q,t['stocks'][k]['price']) for k,q in t['items'].items()))
            if t['seed'] in seeds or key in instances: raise ValueError('overlap')
            seeds.add(t['seed'])
            instances.add(key)
            rows.append(t)
        p=ROOT/(split+'.jsonl')
        with p.open('x') as f:
            for t in rows: print(json.dumps(t,sort_keys=True),file=f)
        hashes[p.name]=digest(p)
    with (ROOT/'manifest.json').open('x') as f: json.dump(hashes,f,indent=2)
    write_protocol(hashes)

def write_protocol(hashes):
    for name,val in [('schemas_v2.json',SCHEMAS),('prompts_v2.json',[prompt(make(0,l)) for l in ('single','transfer')])]:
        p=ROOT/name
        with p.open('x') as f: json.dump(val,f,indent=2)
        hashes[name]=digest(p)
    with (ROOT/'protocol_v2.json').open('x') as f: json.dump(hashes,f,indent=2)
if __name__=='__main__': freeze()
