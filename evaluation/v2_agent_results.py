"""Replay official episodes and summarize the frozen paired evaluation."""
from pathlib import Path
import json,yaml,math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from transformers import AutoTokenizer
from evaluation.v2_diagnose import paired
from evaluation.v2_agent import summarize
from src.v2.trace import check
from src.v2.tasks import load

ROOT=Path('outputs/v2')
FIG=Path('docs/figures/v2')
def records(p):
    return list(map(json.loads,p.open()))

def cause(r):
    m=r['metrics']
    if m['success']: return 'success'
    if r['reason']!='submitted': return r['reason']
    if m['progress']<1: return 'missing_reservation'
    return 'wrong_total'

def main():
    cfg=yaml.safe_load(Path('configs/v2.yaml').read_text())['agent']
    tok=AutoTokenizer.from_pretrained('models/Qwen3-1.7B-SFT',local_files_only=True)
    tasks={r['seed']:r for r in load('train')}
    train=[]
    plans={}
    for arm in ['A3','A4']:
        for suffix,n in [('_smoke',3),('',20)]:
            folder=ROOT/(arm+suffix)
            steps=records(folder/'steps.jsonl')
            rows=records(folder/'episodes.jsonl')
            summary=json.loads((folder/'validated.json').read_text())
            assert len(steps)==summary['steps']==n and len(rows)==n*8 and summary['delta']>0
            assert sum(s['tokens'] for s in steps)==summary['tokens']
            assert all(math.isfinite(s['grad']) for s in steps) and max(s['grad'] for s in steps)>0
            assert any(len(r['trace'])>1 and r['metrics']['legal'] for r in rows)
            plan=[r['seed'] for r in rows]
            assert plans.setdefault(n,plan)==plan
            for i,s in enumerate(steps):
                group=rows[i*8:i*8+8]
                assert all(r['policy_step']==i for r in group)
                assert s['tokens']==sum(r['metrics']['generated'] for r in group)
                for j in [0,4]:
                    g=group[j:j+4]
                    assert len(set(r['seed'] for r in g))==1
                    x=np.array([r['metrics']['outcome' if arm=='A3' else 'process'] for r in g])
                    np.testing.assert_allclose(s['adv'][j:j+4],(x-x.mean())/(x.std(ddof=1)+1e-6),atol=3e-5)
            for r in rows: check(r,tasks[r['seed']],tok,cfg)
            train.append(dict(arm=arm+suffix,n=n,delta=summary['delta'],grad_max=max(s['grad'] for s in steps),
                nonzero=sum(s['grad']>0 for s in steps),seconds=sum(s['seconds'] for s in steps),
                peak=max(s['peak'] for s in steps)/2**30,generated=summary['tokens'],
                success=np.mean([r['metrics']['success'] for r in rows])))
    if (ROOT/'agent_training.csv').exists():
        pd.testing.assert_frame_equal(pd.DataFrame(train),pd.read_csv(ROOT/'agent_training.csv'))
    else: pd.DataFrame(train).to_csv(ROOT/'agent_training.csv',index=False)
    stats=[]; contrasts=[]; cases=[]
    for split in ['iid','ood']:
        test=load(split)
        assert len(test)==96 and not (set(tasks)&{r['seed'] for r in test})
        results={}
        for arm in ['A1','A2','A3','A4']:
            folder=ROOT/'agent_queue'/(arm+'-'+split)
            rows=records(folder/'episodes.jsonl')
            for line,(r,t) in enumerate(zip(rows,test,strict=True),1):
                assert t['seed']==r['seed'] and t['level']==r['level']
                check(r,t,tok,cfg)
                cases.append(dict(split=split,arm=arm,line=line,seed=t['seed'],level=t['level'],reason=cause(r),**r['metrics']))
            report=summarize(rows)
            pd.testing.assert_frame_equal(report.astype({'recovery':'float64'}),pd.read_csv(folder/'summary.csv'))
            stats.append(report.assign(arm=arm,split=split))
            results[arm]=np.array([r['metrics']['success'] for r in rows])
        for ref,arm in [('A1','A2'),('A2','A3'),('A2','A4'),('A3','A4')]:
            contrasts.append(dict(split=split,ref=ref,arm=arm,**paired(results[ref],results[arm])))
    pd.DataFrame(contrasts).to_csv(ROOT/'agent_pairs.csv',index=False)
    c=pd.DataFrame(cases)
    c.to_csv(ROOT/'agent_events.csv',index=False)
    c.groupby(['split','arm','reason']).size().unstack(fill_value=0).to_csv(ROOT/'agent_failure.csv')
    m=pd.concat(stats)
    m.to_csv(ROOT/'agent_results.csv',index=False)
    fig,axs=plt.subplots(2,3,figsize=(14,8))
    for col,ax in zip(['success','progress','tool_valid','recovery','tokens','hacking'],axs.flat):
        m[m.level=='all'].pivot(index='arm',columns='split',values=col).plot.bar(ax=ax,rot=0,title=col)
        if col!='tokens': ax.set_ylim(0,1.08)
    fig.suptitle('Warehouse | 96 per split, greedy, 12 turns | A1 Base, A2 SFT, A3 outcome, A4 process | outputs/v2/agent_results.csv')
    fig.tight_layout()
    fig.savefig(FIG/'agent_official.png')
    print('PASS: 368 training + 768 evaluation episodes')
if __name__=='__main__': main()
