"""Use only V1 training and historical evaluation records."""
import json
from pathlib import Path
import pandas as pd
from transformers import AutoTokenizer
from src.agent.env import replay
from evaluation.freeze import clean
from collections import Counter

def main():
    tok=AutoTokenizer.from_pretrained('models/Qwen3-1.7B-SFT',local_files_only=True)
    counts=Counter()
    for line in open('outputs/agent_v2/v2formal/episodes.jsonl'):
        r=json.loads(line)
        ids,mask=r['ids'],r['action_mask']
        assert len(ids)==len(mask) and set(mask)<={0,1} and sum(mask)==r['metrics']['generated']
        env,actions=replay(r['seed'],ids,mask,tok)
        counts['episodes']+=1
        counts['score_mismatch']+=abs(env.metrics()['score']-r['metrics']['score'])>1e-6
        counts['success_mismatch']+=int(env.metrics()['success']!=r['metrics']['success'])
        counts['response_in_action']+=sum('<tool_response>' in a for a in actions)
        counts['actions']+=len(actions)
        counts['calls']+=sum(a.count('<tool_call>') for a in actions)
        counts['observations']+=sum(m['role']=='tool' for m in r['messages'])
        counts['incomplete']+=int(env.reason!='final')
        counts['success_without_query']+=int(r['metrics']['success'] and not env.found)
    print(dict(counts))
    def questions(name):
        return [clean(p[0]['content']) for p in pd.read_parquet('data/processed/'+name+'.parquet').prompt]
    train=questions('deepscaler_grpo_train_screened')
    val=questions('deepscaler_grpo_val_screened')
    sft=[clean(json.loads(l)['messages'][0]['content']) for l in open('data/processed/reasoning_sft_train.jsonl')]
    frozen=[clean(json.loads(l)['question']) for l in open('data/benchmarks/frozen.jsonl')]
    print('train duplicates, validation overlap, sft-rl overlap, frozen overlap',len(train)-len(set(train)),len(set(train)&set(val)),len(set(sft)&set(train)),len(set(sft+train)&set(frozen)))
    print('Base vs SFT template identical',tok.chat_template==AutoTokenizer.from_pretrained('models/Qwen3-1.7B',local_files_only=True).chat_template)
if __name__=='__main__': main()
