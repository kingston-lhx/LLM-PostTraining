"""Freeze before inference. Reject high character-shingle similarity to training."""
import hashlib,json,random,re,unicodedata
from pathlib import Path
import pandas as pd
import yaml

def clean(s):
    s=s.split('\nSolve the problem step by step.')[0]
    return re.sub(r'\s+', '',unicodedata.normalize('NFKC',s).lower())

def grams(s):
    return {s[i:i+9] for i in range(max(1,len(s)-8))}

def main():
    cfg=yaml.safe_load(Path('configs/benchmark.yaml').read_text())
    data=Path('data')
    train=[json.loads(l)['messages'][0]['content'] for l in open(data/'processed/reasoning_sft_train.jsonl')]
    for name in ['deepscaler_grpo_train_screened','deepscaler_grpo_train','reasoning_grpo_train','deepscaler_grpo_debug','reasoning_grpo_debug']:
        train.extend(p[0]['content'] for p in pd.read_parquet(data/f'processed/{name}.parquet').prompt)
    ref=[grams(s) for s in sorted(set(map(clean,train)))]
    gsm=pd.read_parquet(data/'raw/gsm8k/main/test-00000-of-00001.parquet')
    math=list(map(json.loads,open(data/'benchmarks/math500.jsonl')))
    assert len(math)==500 and len(gsm)==1319
    sets={'gsm8k':[(r.question,r.answer.split('####')[-1].strip().replace(',','')) for r in gsm.itertuples()],
          'math500':[(r['problem'],r['answer']) for r in math]}
    dest=data/'benchmarks/frozen.jsonl'
    with dest.open('x') as f, open('outputs/formal/overlap.jsonl','x') as audit:
        seen=set()
        for name,rows in sets.items():
            pool=[]
            for i,(q,gold) in enumerate(rows):
                s=clean(q)
                g=grams(s)
                score=max(len(g&r)/(len(g)+len(r)-len(g&r)) for r in ref)
                keep=score<.75 and s not in seen
                print(json.dumps([name,i,score,keep]),file=audit)
                seen.add(s)
                if keep:
                    pool.append(dict(dataset=name,index=i,question=q,gold=gold))
            print(name,len(rows),len(pool))
            for row in random.Random(cfg['seed']).sample(pool,cfg['questions_per_dataset']):
                print(json.dumps(row),file=f)
    print(hashlib.sha256(dest.read_bytes()).hexdigest())

if __name__=='__main__':
    main()
