"""Paired descriptive statistics and cost plot. Never used for model selection."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import binomtest

def main():
    root=Path('outputs/benchmark')
    results={}
    for model in ['Qwen3-1.7B-SFT','RL-baseline','RL-dynamic','RL-combined']:
        rows=map(json.loads,open(root/model/'predictions.jsonl'))
        results[model]={(r['dataset'],r['index']):r for r in rows if r['mode']=='greedy'}
    comparisons=[]
    for ref in ['Qwen3-1.7B-SFT','RL-baseline']:
        for model in list(results)[1:]:
            if model==ref: continue
            for dataset in ['gsm8k','math500']:
                pairs=[(a,results[model][key]) for key,a in results[ref].items() if key[0]==dataset]
                assert len(pairs)==200 and all(a['prompt']==b['prompt'] for a,b in pairs)
                wins=sum(a['correct']<b['correct'] for a,b in pairs)
                losses=sum(a['correct']>b['correct'] for a,b in pairs)
                comparisons.append(dict(ref=ref,model=model,dataset=dataset,wins=wins,losses=losses,
                  rescued_limit=sum(a['limit'] and a['correct']<b['correct'] for a,b in pairs),
                  new_limit_loss=sum(b['limit'] and a['correct']>b['correct'] for a,b in pairs),
                  paired_p=binomtest(wins,wins+losses).pvalue if wins+losses else 1))
    pd.DataFrame(comparisons).to_csv(root/'paired.csv',index=False)
    root=Path('outputs/formal')
    d=pd.read_csv(root/'ablation.csv').set_index('name')
    fig,ax=plt.subplots(1,3,figsize=(13,4))
    (d[['used','discarded']]/1e6).plot.bar(stacked=True,ax=ax[0],rot=0,title='Response tokens (millions)')
    d.peak.plot.bar(ax=ax[1],rot=0,title='Peak reserved GiB')
    (d.seconds/3600).plot.bar(ax=ax[2],rot=0,title='Sum of step timers (hours)')
    fig.suptitle('A100 | SFT start, 100 updates, 2 x 4 x 8192 | outputs/formal/ablation.csv')
    fig.tight_layout()
    fig.savefig(root/'cost.png')
if __name__=='__main__': main()
