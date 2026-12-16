import asyncio,json,math,sys,time
from collections import defaultdict
from pathlib import Path
from statistics import mean
import yaml

def pass_k(n,c,k):
    if not (0<=c<=n and 1<=k<=n):
        raise ValueError('invalid count')
    return 1-math.comb(n-c,k)/math.comb(n,k)

def summary(records):
    groups=defaultdict(list)
    for r in records:
        groups[r['dataset'],r['mode']].append(r)
    for (dataset,mode),rows in groups.items():
        draws=defaultdict(list)
        for r in rows:
            draws[r['index']].append(int(r['correct']))
        out=dict(dataset=dataset,mode=mode,questions=len(draws),responses=len(rows),
                 tokens=sum(r['tokens'] for r in rows),avg_tokens=mean(r['tokens'] for r in rows),
                 limit_rate=mean(r['limit'] for r in rows),seconds=sum(r['seconds'] for r in rows))
        for k in ([1] if mode=='greedy' else [1,2,4]):
            out['accuracy' if mode=='greedy' else f'pass@{k}']=mean(pass_k(len(v),sum(v),k) for v in draws.values())
        yield out

def run(model,dest):
    import sglang as sgl
    from transformers import AutoTokenizer
    from src.rewards.dapo_reward import compute_score
    cfg=yaml.safe_load(Path('configs/benchmark.yaml').read_text())
    rows=list(map(json.loads,open('data/benchmarks/frozen.jsonl')))
    assert len(rows)==2*cfg['questions_per_dataset'] and cfg['draws']>=4
    tok=AutoTokenizer.from_pretrained('models/Qwen3-1.7B',local_files_only=True)
    dest.mkdir(parents=True)
    engine=sgl.Engine(model_path=model,dtype='bfloat16',tp_size=1,context_length=8192,
        mem_fraction_static=.65,max_running_requests=cfg['batch'],attention_backend='flashinfer',
        sampling_backend='flashinfer',random_seed=cfg['seed'])
    asyncio.set_event_loop(asyncio.new_event_loop())
    try:
        with (dest/'predictions.jsonl').open('x') as f:
            for name in ['gsm8k','math500']:
                subset=[r for r in rows if r['dataset']==name]
                for mode in ['greedy','sample']:
                    jobs=[(r,0) for r in subset] if mode=='greedy' else [(r,j) for r in subset[:cfg['sample_questions']] for j in range(cfg['draws'])]
                    params=dict(temperature=0 if mode=='greedy' else cfg['temperature'],top_p=1.,max_new_tokens=cfg['max_tokens'],skip_special_tokens=False)
                    for i in range(0,len(jobs),cfg['batch']):
                        chunk=jobs[i:i+cfg['batch']]
                        prompts=[tok.apply_chat_template([dict(role='user',content=r['question']+'\nSolve the problem step by step. Put your final answer in \\boxed{}.')],tokenize=False,add_generation_prompt=True,enable_thinking=True) for r,_ in chunk]
                        assert max(map(lambda x:len(tok.encode(x)),prompts))<=8192-cfg['max_tokens']
                        start=time.monotonic()
                        outputs=engine.generate(prompts,params)
                        elapsed=time.monotonic()-start
                        for (r,j),p,o in zip(chunk,prompts,outputs,strict=True):
                            meta=o['meta_info']
                            n=int(meta['completion_tokens'])
                            score=compute_score(name,o['text'],r['gold'])['acc']
                            print(json.dumps(dict(**r,model=model,draw=j,mode=mode,prompt=p,params=params,response=o['text'],correct=score,tokens=n,limit=n>=cfg['max_tokens'],finish=meta.get('finish_reason'),seconds=elapsed/len(chunk))),file=f,flush=True)
    finally:
        engine.shutdown()
    result=list(summary(map(json.loads,open(dest/'predictions.jsonl'))))
    (dest/'metrics.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]))
