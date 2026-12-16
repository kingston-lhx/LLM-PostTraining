"""Read main + worker metrics. Report only complete runs unless preview."""
import json,math,re,sys,zipfile
from collections import defaultdict
from pathlib import Path
import pandas as pd
root=Path('outputs/formal')
names=['baseline','dynamic','combined']

def sampled(events):
    by_step=defaultdict(dict)
    out={}
    for e in events:
        step=e['step']
        groups=by_step[step]
        if 'selected' not in e:
            for uid,n,a,r in zip(e['uid'],e['length'],e['acc'],e['reward'],strict=True):
                groups.setdefault(uid,[]).append((n,a,r))
            continue
        chosen=set(e['selected'])
        assert len(chosen)==2 and chosen<=groups.keys() and all(len(g)==4 for g in groups.values())
        active={u for u,g in groups.items() if len({a for _,a,_ in g})>1}
        assert chosen<=active
        total=sum(n for g in groups.values() for n,_,_ in g)
        used=sum(n for u in chosen for n,_,_ in groups[u])
        out[step]=dict(sampled=len(groups),accepted=2,rejected=len(groups)-2,
            generated=total,used=used,discarded=total-used,active=len(active)/len(groups),
            overflow=len(active)-2,accuracy=sum(a for u in chosen for _,a,_ in groups[u])/8,
            raw_accuracy=sum(a for g in groups.values() for _,a,_ in g)/(4*len(groups)),
            raw_reward=sum(r for g in groups.values() for _,_,r in g)/(4*len(groups)))
    return out

def parse(name,preview=False):
    base=name=='baseline'
    path=root/name
    log=root/'baseline.log' if base else path/'train.log'
    logs=[log,root/(name+'.snapshot'),root/'baseline.worker' if base else path/'worker.out']
    rows={}
    for file in logs:
        if not file.exists(): continue
        for line in file.open(errors='replace'):
            if 'actor/grad_norm:' not in line: continue
            d=dict(re.findall(r'([\w/]+):([^\s]+)',line))
            if 'step' not in d: continue
            step=int(d['step'])
            keys=['actor/grad_norm','actor/entropy','critic/score/mean','response_length/mean','response_length/clip_ratio','perf/max_memory_reserved_gb','perf/mfu/actor','perf/throughput','timing_s/step','train/num_gen_batches']
            vals=[float(d[k]) for k in keys]
            assert all(map(math.isfinite,vals)),step
            rows[step]=dict(zip('grad entropy reward length limit reserved_GiB mfu throughput seconds batches'.split(),vals))
    extra={} if base else sampled(map(json.loads,(path/'sampling.jsonl').open()))
    if not preview:
        assert set(rows)==set(range(1,101)),sorted(set(range(1,101))-rows.keys())
        assert base or set(extra)==set(rows)
        for k in [50,100]:
            actor=Path(f'checkpoints/reasoning_grpo/formal_{name}/global_step_{k}/actor')
            p=actor/'model_world_size_1_rank_0.pt'
            assert p.stat().st_size>3_000_000_000 and (actor/'huggingface/config.json').exists()
            with zipfile.ZipFile(p) as z:
                assert z.testzip() is None
    for i,r in rows.items():
        n=round(8*r['length'])
        if base:
            r.update(sampled=2,accepted=2,rejected=0,generated=n,used=n,discarded=0,
                     accuracy=r['reward'],raw_accuracy=r['reward'],raw_reward=r['reward'])
        else:
            r.update(extra[i])
            assert r['used']==n and r['sampled']==2*r['batches']
    df=pd.DataFrame.from_dict(rows,orient='index').sort_index()
    if not preview:
        df.to_csv(path.with_suffix('.csv'),index_label='step')
    print(name,len(df),df.generated.sum(),df.grad.max())
    return df

def charts():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    frames={n:pd.read_csv(root/(n+'.csv')) for n in names}
    fig,axes=plt.subplots(4,2,figsize=(13,14))
    for ax,col in zip(axes.flat,['reward','accuracy','grad','entropy','active','length','generated','reserved_GiB']):
        for name,d in frames.items():
            if col in d:
                y=d[col].cumsum() if col=='generated' else d[col].rolling(5,min_periods=1).mean()
                ax.plot(d.step,y,label=name)
        ax.set_title(dict(active='Active fraction before filtering (E1 missing)',generated='Cumulative response tokens incl. rejected',accuracy='Accepted binary accuracy',reward='Accepted shaped reward').get(col,col))
        ax.set_xlabel('Update')
        ax.legend()
    fig.suptitle('Qwen3-1.7B-SFT | 2 x 4, cap 8192 | 5-step means except cost | outputs/formal/*.csv')
    fig.tight_layout()
    fig.savefig(root/'training.png')
    totals=[]
    for n,d in frames.items():
        s=d[['sampled','accepted','rejected','generated','used','discarded','seconds']].sum().to_dict()
        s.update(name=n,peak=d.reserved_GiB.max(),accuracy=d.accuracy.mean(),reward=d.reward.mean(),
                 active=(d.active*d.sampled).sum()/s['sampled'] if 'active' in d else None,
                 matched_prefix=int((d.generated.cumsum()<=frames['baseline'].generated.sum()).sum()))
        totals.append(s)
    pd.DataFrame(totals).to_csv(root/'ablation.csv',index=False)

if __name__=='__main__':
    if sys.argv[1]=='charts': charts()
    else: parse(sys.argv[1],len(sys.argv)>2)
