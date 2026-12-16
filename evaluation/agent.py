import json,re,sys,asyncio
from pathlib import Path
import yaml
import pandas as pd
from src.agent.env import Env,final

from src.agent.env import parse_action as action

def evaluate(model,dest):
    import sglang as sgl
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained('models/Qwen3-1.7B-SFT')
    tools=[yaml.safe_load(Path('configs/inventory.yaml').read_text())['tools'][0]['tool_schema']]
    engine=sgl.Engine(model_path=model,dtype='bfloat16',context_length=2048,
        random_seed=2026,mem_fraction_static=.4,max_running_requests=16,attention_backend='flashinfer')
    asyncio.set_event_loop(asyncio.new_event_loop())
    try:
        with dest.open('x') as f:
            for start in range(3000,3064,16):
                envs=[Env(seed) for seed in range(start,start+16)]
                chats=[[dict(role='user',content=e.data['query']+' /no_think')] for e in envs]
                counts=[0]*16
                for turn in range(5):
                    ids=[i for i,e in enumerate(envs) if not e.done]
                    if not ids: break
                    prompts=[tok.apply_chat_template(chats[i],tools=tools,tokenize=False,add_generation_prompt=True,enable_thinking=False) for i in ids]
                    params=[dict(temperature=0,max_new_tokens=min(192,2048-len(tok.encode(p)))) for p in prompts]
                    assert min(p['max_new_tokens'] for p in params)>0
                    for i,o in zip(ids,engine.generate(prompts,params),strict=True):
                        text=o['text']
                        counts[i]+=o['meta_info']['completion_tokens']
                        chats[i].append(dict(role='assistant',content=text))
                        e=envs[i]
                        obs=e.step(action(text))
                        if not e.done: chats[i].append(dict(role='tool',content=obs))
                for e,c,n in zip(envs,chats,counts):
                    print(json.dumps(dict(**e.metrics(),generated=n,task=e.data,chat=c,reason=e.reason)),file=f,flush=True)
    finally: engine.shutdown()

def chart():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[]
    for name in ['base','sft','rl']:
        df=pd.read_json(f'outputs/agent_v2/{name}.jsonl',lines=True)
        assert len(df)==64 and df.generated.min()>0
        m=df.mean(numeric_only=True).to_dict()
        calls=df.calls.sum()
        rows.append(dict(model=name,**m,tool_success=df.valid.sum()/calls if calls else None,
                         invalid_rate=df.invalid.sum()/calls if calls else None))
    df=pd.DataFrame(rows).set_index('model')
    df.to_csv('outputs/agent_v2/results.csv')
    df[['accuracy','success','invalid_rate','score']].plot.bar(rot=0,title='Inventory | greedy 64 tasks, 5 turns | outputs/agent_v2/*.jsonl')
    plt.tight_layout()
    plt.savefig('outputs/agent_v2/results.png')

if __name__=='__main__':
    if len(sys.argv)==1: chart()
    else: evaluate(sys.argv[1],Path(sys.argv[2]))
