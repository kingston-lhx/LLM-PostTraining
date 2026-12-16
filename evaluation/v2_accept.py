"""Read-only checks of source evidence; write summaries into a new audit directory."""
from pathlib import Path
import json,math,sys,subprocess
import numpy as np,pandas as pd,torch,yaml
from safetensors import safe_open
from evaluation.compare_frozen import validate
from evaluation.v2_diagnose import paired,audit_samples
from src.v2.budget import Budget
from evaluation.v2_warehouse_audit import main as oracle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path('outputs/v2')
def query(folder):
    key='model.layers.14.self_attn.q_proj.weight'
    for p in folder.glob('*.safetensors'):
        with safe_open(p,framework='pt') as f:
            if key in f.keys(): return f.get_tensor(key).float()
    raise ValueError(folder)

def main(dst):
    assert __debug__
    for tag in ['authorized','agent_queue','exports','agent_recheck','calibration','check03','E4','E5']:
        assert (root/tag/'exit').read_text().strip()=='0',tag
    subprocess.run(['sha256sum','-c',str(root/'calibration/frozen.sha256')],check=True)
    subprocess.run(['sha256sum','-c','-'],input=b'126cae8731d6424d5e2b376ffd570a59009b52f94e4abd18d728bab728d1aff5  data/benchmarks/frozen.jsonl\n',check=True)
    aime=root/'aime'
    code=aime/'retry1/exit' if (aime/'retry1/exit').exists() else aime/'exit'
    assert code.read_text().strip()=='0'
    oracle()
    sft=query(Path('models/Qwen3-1.7B-SFT'))
    for arm in ['A3','A4']:
        assert (root/arm/'adapter/adapter_model.safetensors').stat().st_size>0
        assert json.loads((root/arm/'merged_check.json').read_text())['logit_max_abs']<.001
        assert not torch.equal(query(root/arm/'merged'),sft)
    events=pd.read_csv(root/'agent_events.csv')
    assert len(events)==768 and not events.duplicated(['split','arm','seed']).any()
    print('Agent official success counts',events.groupby(['split','arm']).success.sum().to_dict())
    table=[]; metrics=[]; pairs=[]; curves={}
    refs={}
    for arm,name in zip(['SFT','E1','E2','E3','E4','E5'],['Qwen3-1.7B-SFT','RL-baseline','RL-dynamic','RL-combined',None,None]):
        folder=root/arm
        if name:
            bench=Path('outputs/benchmark')/name
            if arm!='SFT':
                d=pd.read_csv(Path('outputs/formal')/(name[3:]+'.csv'))
        else:
            bench=folder/'benchmark'
            d=pd.read_csv(folder/'verified.csv')
            cfg=yaml.safe_load((folder/'config.yaml').read_text())
            prior=yaml.safe_load((root/(arm+'.yaml')).read_text())
            assert cfg==prior
            assert d.step.tolist()==list(range(1,len(d)+1)) and d.grad.map(math.isfinite).all()
            assert (d.lr-1e-6).abs().max()<1e-11
            assert (d.generated==d.used+d.discarded).all()
            assert (d.sampled==d.accepted+d.rejected).all()
            assert (d.accepted==2).all()
            b=Budget(4058737)
            for e in map(json.loads,open(folder/'sampling.jsonl')):
                if 'selected' not in e: b.add(e['step'],e['length'])
                else: assert b.boundary(e['step'])==(e['step']==len(d))
            assert b.closed==len(d)==int((folder/'verified_step').read_text())
            assert b.total==d.generated.sum()
            audit_samples(folder/'sampling.jsonl',d.set_index('step'),arm=='E5')
            assert (folder/f'weights/global_step_{len(d)}/actor/model_world_size_1_rank_0.pt').stat().st_size>3000000000
            weight=query(folder/'model')
            assert weight.isfinite().all() and not torch.equal(weight,sft)
            print(arm,'merged entries changed',int((weight!=sft).sum()))
        if arm!='SFT':
            curves[arm]=d
            table.append(dict(arm=arm,steps=len(d),prior=d.generated.iloc[:-1].sum(),tokens=d.generated.sum(),
                excess=d.generated.sum()-4058737,percent=(d.generated.sum()/4058737-1)*100,
                accepted_tokens=d.used.sum(),rejected_tokens=d.discarded.sum(),groups=d.sampled.sum(),
                kept=d.accepted.sum(),rejected=d.rejected.sum(),nonzero=(d.grad>0).sum(),maxgrad=d.grad.max(),
                seconds=d.seconds.sum(),peak=d.reserved_GiB.max(),acc=d.accuracy.mean(),reward=d.reward.mean(),
                active=(d.active*d.sampled).sum()/d.sampled.sum() if 'active' in d else None))
        rows=validate(bench)
        for r in rows:
            k=(r['dataset'],r['index'],r['mode'],r['draw'])
            frozen=(r['prompt'],r['gold'],r['params'])
            assert refs.setdefault(k,frozen)==frozen
        metrics.extend(dict(arm=arm,**r) for r in json.loads((bench/'metrics.json').read_text()))
        for ds in ['gsm8k','math500']:
            a={x['index']:x for x in rows if x['dataset']==ds and x['mode']=='greedy'}
            for ref in ['SFT','E1','E4']:
                if (ref,ds) not in refs: continue
                v=refs[ref,ds]
                pairs.append(dict(dataset=ds,reference=ref,arm=arm,**paired([v[i]['correct'] for i in a],[a[i]['correct'] for i in a])))
            refs[arm,ds]=a
    for data,name in [(table,'cost'),(metrics,'math'),(pairs,'pairs')]:
        pd.DataFrame(data).to_csv(dst/(name+'.csv'),index=False)
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for ax,(key,title) in zip(axes.flat,[('accuracy','Selected binary accuracy'),('reward','Selected shaped reward'),('grad','Gradient norm'),('active','Active groups (E1 unavailable)'),('limit','Length limit hit rate'),('entropy','Policy entropy')]):
        for arm,d in curves.items():
            if key in d: ax.plot(d.generated.cumsum()/1e6,d[key].rolling(5,min_periods=1).mean(),label=arm)
        ax.axvline(4.058737,ls=':',c='black')
        ax.set(title=title,xlabel='Cumulative response tokens (M)')
        ax.legend(fontsize=7)
    fig.suptitle('SFT start | A100, 2 x 4, 8192 | 5-update means | outputs/formal/*.csv + outputs/v2/E*/verified.csv')
    fig.tight_layout()
    fig.savefig(dst/'cost_curves.png')
    print('V2 ACCEPT PASS')
if __name__=='__main__': main(Path(sys.argv[1]))
