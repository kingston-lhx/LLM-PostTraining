from pathlib import Path
import json,re,sys,zipfile
import pandas as pd
import numpy as np
from evaluation.formal import sampled
from evaluation.v2_diagnose import steps,audit_samples

TARGET=4058737

def verify(arm):
    if arm not in ('E4','E5'): raise ValueError(arm)
    root=Path('outputs/v2')/arm
    path=root/'sampling.jsonl'
    events=sampled(map(json.loads,path.open()))
    budget=list(map(json.loads,(root/'budget.jsonl').open()))
    n=len(events)
    assert list(events)==list(range(1,n+1)) and n==len(budget)
    cumulative=0
    for i,e in enumerate(budget,1):
        assert cumulative<TARGET
        cumulative+=events[i]['generated']
        assert (e['step'],e['total'],e['delta'],e['stop'])==(i,cumulative,cumulative-TARGET,i==n)
    assert cumulative>=TARGET
    raw=root/'worker.out'
    if not raw.exists(): raw=root/'train.log'
    records={}
    for line in raw.read_text(errors='replace').splitlines():
        if 'actor/grad_norm:' not in line: continue
        d=dict(re.findall(r'([\w/]+):([^\s]+)',line))
        i=int(d['step'])
        vals=[float(d[k]) for k in ['actor/grad_norm','actor/entropy','critic/score/mean','response_length/mean',
            'response_length/clip_ratio','perf/max_memory_reserved_gb','perf/mfu/actor','perf/throughput','timing_s/step','train/num_gen_batches']]
        assert np.isfinite(vals).all() and round(vals[3]*8)==events[i]['used']
        records[i]=dict(zip('grad entropy reward length limit reserved_GiB mfu throughput seconds batches'.split(),vals),**events[i])
    assert set(records)==set(events)
    pd.DataFrame.from_dict(records,orient='index').sort_index().to_csv(root/(arm+'.csv'),index_label='step')
    df=steps(arm,root,raw)
    audit_samples(path,df,arm=='E5')
    df.to_csv(root/'verified.csv')
    ck=root/f'weights/global_step_{n}/actor/model_world_size_1_rank_0.pt'
    assert ck.stat().st_size>3_000_000_000
    with zipfile.ZipFile(ck) as z: assert z.testzip() is None
    print(arm,n,cumulative,cumulative-TARGET)
    (root/'verified_step').write_text(str(n))
if __name__=='__main__': verify(sys.argv[1])
