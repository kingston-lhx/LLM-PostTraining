from collections import defaultdict
from pathlib import Path
import json,os,torch
from verl.workers.reward_manager import register
from src.agent.env import Env,final,replay

@register('inventory')
class Manager:
    def __init__(self,tokenizer,**kwargs):
        self.tokenizer=tokenizer

    def __call__(self,data,return_dict=False):
        rewards=torch.zeros_like(data.batch['responses'],dtype=torch.float32)
        stats=defaultdict(list)
        for i,item in enumerate(data):
            b=item.batch
            mask=b['response_mask'].bool()
            att=b['attention_mask'][-mask.numel():].bool()
            assert not (mask & ~att).any() and mask.any()
            info=item.non_tensor_batch
            env=Env(int(info['extra_info']['seed']))
            msgs=[m.model_dump() if hasattr(m,'model_dump') else m for m in info['messages']['messages']]
            actions=[]
            if self.tokenizer is not None:
                env,actions=replay(int(info['extra_info']['seed']), b['responses'][att].tolist(),
                                   mask[att].tolist(),self.tokenizer)
                turns=len(actions)
            else:
                turns=0
                for msg in msgs:
                    if msg['role']!='assistant' or env.done: continue
                    turns+=1
                    if msg.get('tool_calls'):
                        for call in msg['tool_calls']:
                            if env.done: break
                            fn=call['function']
                            env.step(fn['arguments'] if fn['name']=='inventory' else {})
                    elif msg is msgs[-1]:
                        env.step(final(msg['content'] or ''))
            metrics=env.metrics()
            observed=info['reward_scores'].get('inventory',0)
            if not observed or not any(m['role']=='tool' for m in msgs):
                metrics['success']=0
                metrics['score']=min(metrics['score'],.6*metrics['accuracy'])
            metrics.update(turns=turns,generated=int(mask.sum()),context=int((att&~mask).sum()))
            rewards[i,mask.nonzero()[-1].item()]=metrics['score']
            for k,v in metrics.items(): stats[k].append(v)
            with (Path(os.environ['AGENT_OUT'])/'episodes.jsonl').open('a') as f:
                print(json.dumps(dict(metrics=metrics,actions=actions,messages=msgs,seed=int(info['extra_info']['seed']),
                    ids=b['responses'][att].tolist(),action_mask=mask[att].int().tolist()),default=str),file=f)
        return dict(reward_tensor=rewards,reward_extra_info=dict(stats)) if return_dict else rewards
