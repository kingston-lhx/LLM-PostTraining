from pathlib import Path
import pandas as pd
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evaluation.benchmark import summary

def validate(dest):
    rows=list(map(json.loads,open(dest/'predictions.jsonl')))
    fixed=list(map(json.loads,open('data/benchmarks/frozen.jsonl')))
    expected={(r['dataset'],r['index'],m,j) for i,r in enumerate(fixed)
              for m in ['greedy','sample'] for j in range(1 if m=='greedy' else (4 if i%200<32 else 0))}
    assert len(rows)==len(expected)==656
    for r in rows:
        expected.remove((r['dataset'],r['index'],r['mode'],r['draw']))
        assert r['correct'] in [0,1] and 0<r['tokens']<=4096
    assert list(summary(rows))==json.loads((dest/'metrics.json').read_text())
    return rows

def main():
    out=Path('outputs/benchmark')
    stats=[]
    results={}
    for name in ['Qwen3-1.7B','Qwen3-1.7B-SFT','RL-baseline','RL-dynamic','RL-combined']:
        rows=validate(out/name)
        results[name]={(r['dataset'],r['index']):r for r in rows if r['mode']=='greedy'}
        stats.extend(dict(model=name,**s) for s in summary(rows))
    df=pd.DataFrame(stats)
    df.to_csv(out/'summary.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(13,6))
    for ax,metric in zip(axs,['accuracy','pass@1']):
        df.dropna(subset=[metric]).pivot(index='model',columns='dataset',values=metric).plot.bar(ax=ax,rot=25,ylim=(0,1))
        ax.set_title('Greedy n=200' if metric=='accuracy' else 'Sampled pass@1 n=32 x 4')
    fig.suptitle('Frozen questions | cap 4096 | strict boxed + thinking | outputs/benchmark/*/predictions.jsonl')
    fig.tight_layout()
    fig.savefig(out/'comparison.png')
    with (out/'changes.jsonl').open('x') as f:
        for name,preds in results.items():
            for key,r in preds.items():
                ref=results['Qwen3-1.7B-SFT'][key]
                assert ref['prompt']==r['prompt']
                if r['correct']!=ref['correct']:
                    print(json.dumps([name,key,r['correct']-ref['correct'],r['limit'],r['response'][-300:]]),file=f)

if __name__=='__main__':
    main()
