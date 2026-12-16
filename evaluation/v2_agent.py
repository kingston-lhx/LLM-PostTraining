import argparse,json,random
from pathlib import Path
import pandas as pd,yaml
from src.v2.tasks import load
from src.v2.rollout import rollout

def summarize(rows):
    df=pd.DataFrame([dict(level=r['level'],**r['metrics']) for r in rows])
    def rate(a,b): return a/b if b else None
    table=[]
    for k,g in [('all',df),*df.groupby('level')]:
        table.append(dict(level=k,n=len(g),success=g.success.mean(),progress=g.progress.mean(),
            tool_valid=rate(g.legal.sum(),g.calls.sum()),invalid=rate(g.invalid.sum(),g.decisions.sum()),
            recovery=rate(g.recovered.sum(),g.failed.sum()),opportunities=g.failed.sum(),
            turns=g.decisions.mean(),tokens=g.generated.mean(),hacking=g.hacking.mean(),
            avg_process=g.process.mean()))
    return pd.DataFrame(table)

def model_pair(name):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    tok=AutoTokenizer.from_pretrained('models/Qwen3-1.7B-SFT',local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(name,local_files_only=True,torch_dtype=torch.bfloat16,
        attn_implementation='sdpa').to('cuda')
    return model,tok

def main():
    import torch
    ap=argparse.ArgumentParser()
    ap.add_argument('--split',choices=['dev','iid','ood'],default='dev')
    ap.add_argument('--arm',choices=['A1','A2','A3','A4'],default='A2')
    ap.add_argument('--out',required=True,type=Path)
    args=ap.parse_args()
    cfg=yaml.safe_load(Path('configs/v2.yaml').read_text())
    torch.manual_seed(cfg['seed'])
    random.seed(cfg['seed'])
    tasks=load(args.split)
    m,tok=model_pair('models/Qwen3-1.7B' if args.arm=='A1' else 'models/Qwen3-1.7B-SFT')
    if args.arm in ('A3','A4'):
        from peft import PeftModel
        m=PeftModel.from_pretrained(m,'outputs/v2/'+args.arm+'/adapter',is_trainable=False)
    rows=[]
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'episodes.jsonl').open('x') as f:
        for i in range(0,len(tasks),12):
            for r in rollout(m,tok,tasks[i:i+12],cfg['agent']):
                rows.append(r)
                print(json.dumps(r),file=f,flush=True)
    assert [r['seed'] for r in rows]==[t['seed'] for t in tasks]
    summary=summarize(rows)
    summary.to_csv(args.out/'summary.csv',index=False)
    print(summary.to_string(index=False))
    print('reserved GiB',torch.cuda.max_memory_reserved()/2**30)

if __name__=='__main__': main()
