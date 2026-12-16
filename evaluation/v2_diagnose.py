import re,json,sys
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binomtest

def steps(name,root,raw,events=None):
    rows={}
    for line in raw.read_text(errors='replace').splitlines():
        if 'actor/grad_norm:' not in line: continue
        d=dict(re.findall(r'([\w/]+):([^\s]+)',line))
        i=int(d['step'])
        values=[float(d[k]) for k in ('actor/pg_clipfrac','timing_s/gen','actor/lr','actor/grad_norm')]
        if i in rows and rows[i]!=values: raise ValueError('conflicting steps')
        rows[i]=values
    df=pd.read_csv(root/(name+'.csv')).set_index('step')
    assert set(rows)==set(df.index)
    for i,(clip,t,lr,g) in rows.items():
        assert np.isclose(df.at[i,'grad'],g) and np.isclose(lr,1e-6,rtol=1e-5,atol=1e-12)
        df.loc[i,['clip','gen_s','lr']]=[clip,t,lr]
    df['rollout_tok_s']=df.generated/df.gen_s
    df['retained']=df.used/df.generated
    df['updates_per_M']=df.index*1e6/df.generated.cumsum()
    df['run']=name
    return df

def audit_samples(path,d,shaping):
    groups={}
    selected=set()
    closed=set()
    for e in map(json.loads,path.open()):
        step=e['step']
        assert step not in closed
        if 'selected' in e:
            from collections import Counter
            c=Counter(e['selected'])
            assert len(c)==2 and set(c.values())=={4}
            for uid in c: assert groups[uid][0]['step']==step
            selected.update(c)
            closed.add(step)
            continue
        for uid,l,a,r in zip(e['uid'],e['length'],e['acc'],e['reward'],strict=True):
            assert 0<l<=8192 and a in (0,1)
            assert abs(r-(a-(max(l-6144,0)/4096 if shaping else 0)))<1e-6
            groups.setdefault(uid,[]).append(dict(step=step,length=l,acc=a,reward=r))
    assert closed==set(d.index)
    rows=[]
    for uid,g in groups.items():
        assert len(g)==4 and len({x['step'] for x in g})==1
        active=len({x['acc'] for x in g})>1
        assert uid not in selected or active
        for x in g: rows.append(dict(**x,uid=uid,active=active,chosen=uid in selected))
    f=pd.DataFrame(rows)
    for i,g in f.groupby('step'):
        used=g[g.chosen]
        assert len(g)==8*d.at[i,'batches'] and len(used)==8
        assert g.length.sum()==d.at[i,'generated'] and used.length.sum()==d.at[i,'used']
        assert np.isclose(used.reward.mean(),d.at[i,'reward']) and np.isclose(g.active.mean(),d.at[i,'active'])
    return f

def paired(a,b):
    delta=np.asarray(b,dtype=float)-np.asarray(a,dtype=float)
    w,l=int((delta>0).sum()),int((delta<0).sum())
    ci=np.quantile(np.random.default_rng(2026).choice(delta,(10000,len(delta))).mean(1),[.025,.975])
    return dict(delta=delta.mean(),wins=w,losses=l,low=ci[0],high=ci[1],
                p=binomtest(w,w+l).pvalue if w+l else 1.)

def diagnose(out,fig):
    root=Path('outputs/formal')
    frames=[]
    for n in ['baseline','dynamic','combined']:
        raw=root/'baseline.snapshot' if n=='baseline' else root/n/'worker.out'
        d=steps(n,root,raw)
        assert len(d)==100
        frames.append(d)
        if n!='baseline':
            f=audit_samples(root/n/'sampling.jsonl',d,n=='combined')
            f.to_csv(out/(n+'_samples.csv'),index=False)
            print(n,'selected/rejected acc',f.groupby('chosen').acc.mean().to_dict(),
                  'long correct',len(f[(f.acc==1)&(f.length>6144)]),int(f.acc.sum()),
                  'penalty on correct',(f.acc-f.reward)[f.acc==1].mean())
        print(n,d.generated.sum(),round(d.generated.sum()/d.gen_s.sum(),2),round(d.used.sum()/d.generated.sum(),4),d['clip'].max())
    data=pd.concat(frames)
    data.to_csv(out/'steps.csv')
    canvas,axs=plt.subplots(4,3,figsize=(15,14))
    for ax,col in zip(axs.flat,'reward accuracy grad length limit active entropy clip rollout_tok_s retained updates_per_M generated'.split()):
        for d in frames:
            if col not in d: continue
            y=d[col].cumsum() if col=='generated' else d[col].rolling(5,min_periods=1).mean()
            ax.plot(d.index,y,label=d.run.iloc[0])
        ax.set_title(dict(reward='Selected shaped reward',accuracy='Selected binary acc',active='Active groups (E1 unknown)',limit='Length = 8192',clip='Actor pg_clipfrac',retained='Used / generated tokens',generated='Cumulative generated tokens',updates_per_M='Updates / million generated tokens',rollout_tok_s='All response tokens / gen second').get(col,col))
        ax.legend(fontsize=7)
    canvas.suptitle('V1 | A100, SFT, 2 x 4, cap 8192 | updates 1-100, 5-step means except cumulative cost | outputs/v2/steps.csv')
    canvas.tight_layout()
    canvas.savefig(fig/'steps.png')
    plt.close(canvas)
    bench=[]
    for p in sorted(Path('outputs/benchmark').glob('*/predictions.jsonl')):
        for r in map(json.loads,p.open()):
            if r['mode']!='greedy': continue
            t=r['response']
            reason='correct' if r['correct'] else 'cap' if r['limit'] else 'unfinished' if '</think>' not in t else 'missing_box' if '\\boxed' not in t.rsplit('</think>',1)[-1] else 'verification_failed'
            bench.append(dict(model=p.parent.name,dataset=r['dataset'],idx=r['index'],correct=r['correct'],length=r['tokens'],limit=r['limit'],reason=reason))
    b=pd.DataFrame(bench)
    assert len(b)==2000 and not b.duplicated(['model','dataset','idx']).any()
    b.to_csv(out/'greedy.csv',index=False)
    failures=b.groupby(['dataset','model','reason']).size().unstack(fill_value=0)
    failures.to_csv(out/'failures.csv')
    print(failures.loc['math500'].to_string())
    b.groupby(['model','dataset','limit']).correct.agg(['size','mean']).to_csv(out/'cap.csv')
    canvas,ax=plt.subplots(2,2,figsize=(13,9))
    pairs=[]
    for j,(dataset,g) in enumerate(b.groupby('dataset')):
        pivot=g.pivot(index='idx',columns='model',values='correct')
        for m,h in g.groupby('model'):
            z=h.groupby(pd.cut(h.length,[0,1024,2048,3072,4095,4096]),observed=True).correct.agg(['size','mean'])
            a=ax[0,j]
            a.scatter([i.right for i in z.index],z['mean'],s=z['size']*2+4,label=m,alpha=.65)
            if m.startswith('RL'):
                pairs.append(dict(model=m,dataset=dataset,**paired(pivot['Qwen3-1.7B-SFT'],pivot[m])))
        a.set(title=dataset,xlabel='Token bin upper edge (area ~ count)',ylabel='Greedy accuracy',ylim=(-.05,1.05))
        a.legend(fontsize=7)
        failures.loc[dataset].drop(columns='correct').plot.bar(stacked=True,ax=ax[1,j],rot=20,ylabel='Errors / 200')
    pd.DataFrame(pairs).to_csv(out/'paired.csv',index=False)
    canvas.suptitle('Frozen greedy subsets | 4096 cap | outputs/v2/greedy.csv | final bin = 4096 only')
    canvas.tight_layout()
    canvas.savefig(fig/'length.png')

if __name__=='__main__':
    diagnose(Path('outputs/v2'),Path('docs/figures/v2'))
