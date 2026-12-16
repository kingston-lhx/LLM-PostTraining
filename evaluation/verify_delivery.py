"""Low-memory, read-only checks against materialized results."""
import json
from pathlib import Path
import pandas as pd
from safetensors import safe_open
from evaluation.compare_frozen import validate
from src.agent.env import task

def weight(model):
    key='model.layers.14.self_attn.q_proj.weight'
    for p in Path('models',model).glob('*.safetensors'):
        with safe_open(p,framework='pt') as f:
            if key in f.keys(): return f.get_tensor(key).float()
    raise ValueError(model)

def verify():
    sft=weight('Qwen3-1.7B-SFT')
    for m in ['RL-baseline','RL-dynamic','RL-combined','Inventory-RL-v2']:
        w=weight(m)
        assert w.isfinite().all() and not w.equal(sft)
        print(m,'merged q_proj changed entries',int((w!=sft).sum()))
    for m in ['Qwen3-1.7B','Qwen3-1.7B-SFT','RL-baseline','RL-dynamic','RL-combined']:
        print(m,len(validate(Path('outputs/benchmark',m))))
    for name in ['baseline','dynamic','combined']:
        d=pd.read_csv('outputs/formal/'+name+'.csv')
        assert list(d.step)==list(range(1,101))
        assert (d.generated==d.used+d.discarded).all() and (d.sampled==d.accepted+d.rejected).all()
    root=Path('outputs/agent_v2')
    for exp,n in [('v2smoke',3),('v2formal',20)]:
        assert json.loads((root/exp/'validated.json').read_text())['max_delta']>0
        a=list(map(json.loads,open(root/exp/'episodes.jsonl')))
        assert len(a)==n*8
        assert all(1000<=r['seed']<1128 and len(r['ids'])==len(r['action_mask']) and
                   sum(r['action_mask'])==r['metrics']['generated'] for r in a)
        assert any(r['metrics']['success'] and r['metrics']['context']>0 for r in a)
    for m in ['base','sft','rl']:
        a=list(map(json.loads,open(root/(m+'.jsonl'))))
        assert [r['task'] for r in a]==list(map(task,range(3000,3064)))
        print(m,'success',sum(r['success'] for r in a))
    print('PASS')

if __name__=='__main__': verify()
