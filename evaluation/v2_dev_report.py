from pathlib import Path
import json,yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from transformers import AutoTokenizer
from src.v2.trace import check
from src.v2.tasks import load
from evaluation.v2_agent import summarize

def report():
    base=Path('outputs/v2/calibration')
    cfg=yaml.safe_load((base/'v2.yaml').read_text())['agent']
    tok=AutoTokenizer.from_pretrained('models/Qwen3-1.7B-SFT',local_files_only=True)
    ref=load('dev')
    frames=[]
    for arm in ['A1','A2']:
        rows=list(map(json.loads,(base/arm/'episodes.jsonl').open()))
        for r,t in zip(rows,ref,strict=True):
            assert r['seed']==t['seed']
            check(r,t,tok,cfg)
        summary=summarize(rows)
        pd.testing.assert_frame_equal(summary,pd.read_csv(base/arm/'summary.csv'))
        frames.append(summary.assign(arm=arm))
        print(arm,'episodes',len(rows),'tokens',sum(r['metrics']['generated'] for r in rows),
              'correct answer',sum(r['metrics']['answer_correct'] for r in rows))
    df=pd.concat(frames)
    fig,axs=plt.subplots(2,2,figsize=(10,7))
    for ax,col in zip(axs.flat,['success','progress','invalid','tokens']):
        df.pivot(index='level',columns='arm',values=col).loc[['single','retry','pair','all']].plot.bar(ax=ax,rot=0,title=col)
        if col!='tokens': ax.set_ylim(0,1.1)
    fig.suptitle('Warehouse DEV | 12 per level, greedy, max 12 turns | A1 Base, A2 SFT | outputs/v2/calibration')
    fig.tight_layout()
    fig.savefig('docs/figures/v2/dev.png')
    print('PASS')
if __name__=='__main__': report()
