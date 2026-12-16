"""Append actual sampled IDs; never re-tokenize previous model actions."""
import json,time
from src.v2.warehouse import Warehouse,SCHEMAS,prompt

def initial(tok,t):
    return tok.apply_chat_template([dict(role='user',content=prompt(t))],tools=SCHEMAS,
        tokenize=True,add_generation_prompt=True,enable_thinking=False)

def observation(tok,obs):
    s='\n<|im_start|>user\n<tool_response>\n'+json.dumps(obs)+'\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    return tok.encode(s,add_special_tokens=False)

def rollout(model,tok,tasks,cfg,sample=False):
    import torch
    from transformers import GenerationConfig
    model.eval()
    envs=[Warehouse(t,cfg['turns'],cfg['timeout_s']) for t in tasks]
    ids=[initial(tok,t) for t in tasks]
    masks=[[0]*len(x) for x in ids]
    traces=[[] for t in tasks]
    eos=tok.eos_token_id
    start=time.monotonic()
    for _ in range(cfg['turns']):
        live=[]
        for i,e in enumerate(envs):
            if e.done: continue
            if len(ids[i])+cfg['action_tokens']>cfg['context']:
                e.done='tokens'
            else: live.append(i)
        if not live: break
        width=max(len(ids[i]) for i in live)
        inputs=torch.full((len(live),width),tok.pad_token_id,dtype=torch.long,device=model.device)
        att=torch.zeros_like(inputs)
        for j,i in enumerate(live):
            inputs[j,-len(ids[i]):]=torch.tensor(ids[i],device=model.device)
            att[j,-len(ids[i]):]=1
        kwargs=dict(max_new_tokens=cfg['action_tokens'],do_sample=sample,
            eos_token_id=eos,pad_token_id=tok.pad_token_id,use_cache=True)
        if sample: kwargs.update(temperature=cfg['temperature'],top_k=0,top_p=1.)
        with torch.no_grad():
            generated=model.generate(input_ids=inputs,attention_mask=att,
                                     use_model_defaults=False,generation_config=GenerationConfig(**kwargs))[:,width:].tolist()
        for i,y in zip(live,generated,strict=True):
            e=envs[i]
            ended=eos in y
            y=y[:y.index(eos)+1] if ended else y
            text=tok.decode(y[:-1] if ended else y,skip_special_tokens=False)
            ids[i].extend(y)
            masks[i].extend([1]*len(y))
            if not ended:
                e.done='truncated'
                obs={'status':'truncated'}
            else:
                obs=e.step(text)
            traces[i].append(dict(text=text,obs=obs,tokens=len(y)))
            if not e.done:
                extra=observation(tok,obs)
                if len(ids[i])+len(extra)>cfg['context']:
                    e.done='tokens'
                else:
                    ids[i].extend(extra)
                    masks[i].extend([0]*len(extra))
    return [dict(seed=e.task['seed'],level=e.task['level'],ids=x,mask=m,trace=t,
        events=e.history,reason=e.done,metrics=dict(**e.metrics(),generated=sum(m),decisions=len(t)),
        batch_seconds=time.monotonic()-start) for e,x,m,t in zip(envs,ids,masks,traces,strict=True)]
