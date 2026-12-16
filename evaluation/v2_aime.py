"""Separate frozen diagnostic. No training or prompt selection."""
import json,sys,time,hashlib,asyncio
from pathlib import Path
import pandas as pd
from evaluation.freeze import clean,grams
from evaluation.v2_diagnose import paired
DATA=Path('data/v2/aime')
ROOT=Path('outputs/v2/aime')
MODELS=['Qwen3-1.7B','Qwen3-1.7B-SFT','RL-baseline','RL-dynamic','RL-combined']
EXPECTED=['b91b3c96f05d9635d2a0692b124ebe023c1ff59cb19c074275e6c4b349d0659e','16a2dcfbbf9db1b11f8a69a3ba5e4cac73e3641b19a37e2307e9c12240bbed5e']

def freeze():
    ref=[json.loads(l)['messages'][0]['content'] for l in open('data/processed/reasoning_sft_train.jsonl')]
    for n in ['deepscaler_grpo_train','deepscaler_grpo_train_screened','reasoning_grpo_train','reasoning_grpo_debug','deepscaler_grpo_debug']:
        ref.extend(p[0]['content'] for p in pd.read_parquet('data/processed/'+n+'.parquet').prompt)
    grams_ref=[grams(clean(x)) for x in ref]
    seen=set()
    rows=[]
    for level,digest in zip(['I','II'],EXPECTED):
        path=DATA/(level+'.jsonl')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
        items=list(map(json.loads,path.open()))
        assert len(items)==15
        for i,r in enumerate(items,1):
            r['raw_answer']=r['answer']
            r['answer']=r['answer'].removesuffix(r'^\circ')
            q=clean(r['question'])
            assert q not in seen and 0<=int(r['answer'])<1000
            seen.add(q)
            g=grams(q)
            mx=max(len(g&s)/(len(g)+len(s)-len(g&s)) for s in grams_ref)
            rows.append(dict(**r,id=f'{level}-{i}',max_jaccard=mx,overlap=mx>=.75))
    print('max similarity',max(x['max_jaccard'] for x in rows),'flagged',sum(x['overlap'] for x in rows))
    with (DATA/'frozen.json').open('x') as f: json.dump(rows,f,sort_keys=True)
    with (DATA/'sha256').open('x') as f: print(hashlib.sha256((DATA/'frozen.json').read_bytes()).hexdigest(),file=f)

def run(name):
    import sglang as sgl
    from transformers import AutoTokenizer
    from src.rewards.dapo_reward import compute_score
    assert name in MODELS
    path=DATA/'frozen.json'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==(DATA/'sha256').read_text().strip()
    rows=json.loads(path.read_text())
    tok=AutoTokenizer.from_pretrained('models/Qwen3-1.7B',local_files_only=True)
    params=dict(temperature=0.,top_p=1.,max_new_tokens=4096,skip_special_tokens=False)
    prompts=[tok.apply_chat_template([dict(role='user',content=r['question']+'\nSolve the problem step by step. Put your final answer in \\boxed{}.')],tokenize=False,add_generation_prompt=True,enable_thinking=True) for r in rows]
    assert max(len(tok.encode(p)) for p in prompts)<=4096
    engine=sgl.Engine(model_path='models/'+name,dtype='bfloat16',tp_size=1,context_length=8192,
        mem_fraction_static=.65,max_running_requests=32,attention_backend='flashinfer',
        sampling_backend='flashinfer',random_seed=2026)
    asyncio.set_event_loop(asyncio.new_event_loop())
    try:
        start=time.monotonic()
        outputs=engine.generate(prompts,params)
        elapsed=time.monotonic()-start
        with (ROOT/(name+'.jsonl')).open('x') as f:
            for r,p,o in zip(rows,prompts,outputs,strict=True):
                m=o['meta_info']
                acc=compute_score('aime',o['text'],r['answer'])['acc']
                n=int(m['completion_tokens'])
                assert 0<n<=4096
                print(json.dumps(dict(**r,prompt=p,response=o['text'],model=name,config=params,correct=acc,
                    tokens=n,limit=n>=4096,finish=m.get('finish_reason'),batch_seconds=elapsed)),file=f)
    finally: engine.shutdown()

def report():
    data={m:list(map(json.loads,(ROOT/(m+'.jsonl')).open())) for m in MODELS}
    ref=data[MODELS[1]]
    assert len(set(r['id'] for r in ref))==30
    results=[]
    for m,rows in data.items():
        assert len(rows)==30 and all(x['prompt']==y['prompt'] and x['answer']==y['answer'] for x,y in zip(rows,ref))
        keep=[r for r in rows if not r['overlap']]
        score=[r['correct'] for r in keep]
        results.append(dict(model=m,n=len(keep),correct=sum(score),acc=sum(score)/len(keep),
            tokens=sum(r['tokens'] for r in rows),cap=sum(r['limit'] for r in keep),
            **paired([r['correct'] for r in ref if not r['overlap']],score)))
    pd.DataFrame(results).to_csv(ROOT/'summary.csv',index=False)
if __name__=='__main__':
    if sys.argv[1]=='freeze': freeze()
    elif sys.argv[1]=='report': report()
    else: run(sys.argv[1])
