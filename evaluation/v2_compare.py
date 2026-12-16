"""Only show measured endpoints. No interpolated benchmark scores."""
from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evaluation.v2_diagnose import paired
from evaluation.compare_frozen import validate

def main():
    root=Path('outputs/v2')
    rows=[]
    paired_rows=[]
    predictions={}
    for arm,model in zip(['E1','E2','E3','E4','E5'],['baseline','dynamic','combined',None,None]):
        if model:
            d=pd.read_csv(f'outputs/formal/{model}.csv')
            folder=Path('outputs/benchmark/RL-'+model)
        else:
            if not (root/arm/'exit').exists() or (root/arm/'exit').read_text().strip()!='0': continue
            d=pd.read_csv(root/arm/'verified.csv')
            folder=root/arm/'benchmark'
        data=validate(folder)
        for ds in ['gsm8k','math500']:
            v={x['index']:x for x in data if x['dataset']==ds and x['mode']=='greedy'}
            ref=predictions.setdefault(ds,v)
            assert len(v)==200 and all(v[k]['prompt']==ref[k]['prompt'] for k in ref)
            if arm!='E1':
                paired_rows.append(dict(arm=arm,dataset=ds,**paired([ref[k]['correct'] for k in ref],[v[k]['correct'] for k in ref])))
            rows.append(dict(arm=arm,dataset=ds,steps=len(d),generated=d.generated.sum(),delta=d.generated.sum()-4058737,
                hours=d.seconds.sum()/3600,accuracy=sum(r['correct'] for r in v.values())/len(v)))
    frame=pd.DataFrame(rows)
    frame.to_csv(root/'endpoints.csv',index=False)
    pd.DataFrame(paired_rows).to_csv(root/'vs_E1.csv',index=False)
    fig,axs=plt.subplots(2,2,figsize=(12,8))
    for j,(ds,g) in enumerate(frame.groupby('dataset')):
        for i,x in enumerate(['generated','hours']):
            ax=axs[j,i]
            for n,r in enumerate(g.itertuples()):
                val=getattr(r,x)
                ax.scatter(val,r.accuracy,label=r.arm)
                ax.annotate(r.arm,(val,r.accuracy),xytext=(0,6+n*10),textcoords='offset points',ha='center')
            ax.set(xlabel='Response tokens incl. rejected' if i==0 else 'Sum of step timers (h)',ylabel=ds+' greedy accuracy')
            ax.margins(x=.15,y=.38)
            if g.accuracy.nunique()==1: ax.set_ylim(.84,.96)
    fig.suptitle('Frozen 200 per dataset | cap 4096 | measured checkpoints only | outputs/v2/endpoints.csv')
    fig.tight_layout()
    fig.savefig('docs/figures/v2/endpoints.png')
if __name__=='__main__': main()
