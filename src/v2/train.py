"""Single-policy, one update per batch. Training disabled unless explicitly enabled."""
import json,os,random,sys,time
from pathlib import Path
import torch,yaml
from src.v2.tasks import load
from src.v2.objective import grouped,objective
from src.v2.rollout import rollout

def logps(model,ids,mask,temp,chunk=32):
    if len(ids)!=len(mask) or mask[0] or not any(mask) or temp<=0: raise ValueError('alignment')
    x=torch.tensor([ids],device=model.device)
    pos=torch.tensor(mask,device=model.device,dtype=torch.bool).nonzero().flatten()
    # Qwen3 computes only requested logits, avoiding a context x vocab matrix.
    logits=model(input_ids=x[:,:-1],logits_to_keep=pos-1,use_cache=False).logits[0]
    if logits.size(0)!=len(pos): raise ValueError('unexpected logit indices')
    y=x[0,pos]
    return torch.cat([-torch.nn.functional.cross_entropy(a.float()/temp,b,reduction='none')
        for a,b in zip(logits.split(chunk),y.split(chunk),strict=True)])

def update(model,opt,rows,key,temp,limit):
    # Rollout and differentiation use identical eval-mode parameters (zero dropout).
    model.eval()
    opt.zero_grad(set_to_none=True)
    n=len(rows)
    width=max(len(r['mask']) for r in rows)
    mask=torch.zeros((n,width),dtype=torch.bool)
    rewards=torch.zeros((n,width))
    for i,r in enumerate(rows):
        m=torch.tensor(r['mask'],dtype=torch.bool)
        mask[i,:len(m)]=m
        if not m.any(): raise ValueError('empty action')
        rewards[i,m.nonzero()[-1].item()]=r['metrics'][key]
    a=grouped(rewards,[r['seed'] for r in rows],mask)
    for i,r in enumerate(rows):
        if not a[i].any(): continue
        logp=logps(model,r['ids'],r['mask'],temp)[None,:]
        adv=a[i,mask[i]][None,:].to(logp.device)
        loss=objective(logp,logp.detach(),logp.detach(),adv,torch.ones_like(logp,dtype=torch.bool))/n
        if not torch.isfinite(loss): raise ValueError('objective')
        loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),limit,error_if_nonfinite=True)
    opt.step()
    return dict(grad=float(norm),adv=[float(x[m][0]) for x,m in zip(a,mask,strict=True)])

def main(arm,stage):
    if os.getenv('V2_TRAIN_AUTHORIZED')!='yes': raise PermissionError('training disabled')
    if arm not in ('A3','A4') or stage not in ('smoke','formal'): raise ValueError('arm')
    from peft import LoraConfig,get_peft_model
    from evaluation.v2_agent import model_pair
    conf=yaml.safe_load(Path('configs/v2.yaml').read_text())
    cfg,adapter=conf['agent'],conf['adapter']
    root=Path('outputs/v2')
    dest=root/(arm+('_smoke' if stage=='smoke' else ''))
    if stage=='formal':
        for name in ('A3','A4'):
            if not (root/(name+'_smoke')/'validated.json').is_file(): raise ValueError('missing smoke')
    dest.mkdir()
    (dest/'config.json').write_text(json.dumps(conf))
    seed=conf['seed']
    torch.manual_seed(seed)
    model,tok=model_pair('models/Qwen3-1.7B-SFT')
    model=get_peft_model(model,LoraConfig(r=adapter['rank'],lora_alpha=adapter['alpha'],
        target_modules=adapter['targets'],lora_dropout=0.,task_type='CAUSAL_LM'))
    params={k:p for k,p in model.named_parameters() if p.requires_grad}
    if not params or not all('lora_' in k for k in params): raise ValueError('trainable parameters')
    initial={k:p.detach().cpu().clone() for k,p in params.items()}
    opt=torch.optim.AdamW(params.values(),lr=adapter['lr'],weight_decay=0.)
    tasks=load('train')
    random.Random(seed).shuffle(tasks)
    key='outcome' if arm=='A3' else 'process'
    total=cfg['smoke'] if stage=='smoke' else cfg['steps']
    size=cfg['prompts']
    if size*total>len(tasks): raise ValueError('train set exhausted')
    stats=[]
    with (dest/'episodes.jsonl').open('x') as f,(dest/'steps.jsonl').open('x') as g:
        for i in range(total):
            torch.manual_seed(seed+i)
            batch=[t for t in tasks[i*size:(i+1)*size] for _ in range(cfg['group'])]
            start=time.monotonic()
            rows=rollout(model,tok,batch,cfg,sample=True)
            for r in rows:
                print(json.dumps(dict(**r,arm=arm,policy_step=i)),file=f,flush=True)
            s=update(model,opt,rows,key,cfg['temperature'],adapter['max_grad_norm'])
            s.update(step=i+1,tokens=sum(r['metrics']['generated'] for r in rows),
                     seconds=time.monotonic()-start,peak=torch.cuda.max_memory_reserved())
            print(json.dumps(s),file=g,flush=True)
            stats.append(s)
    delta=max(float((p.detach().cpu()-initial[k]).abs().max()) for k,p in params.items())
    if not (delta>0 and all(p.isfinite().all() for p in params.values()) and max(s['grad'] for s in stats)>0):
        raise ValueError('no finite parameter change')
    episodes=list(map(json.loads,(dest/'episodes.jsonl').open()))
    if not any(len(r['trace'])>1 and r['metrics']['legal'] for r in episodes): raise ValueError('no interaction')
    from src.v2.trace import check
    by_id={t['seed']:t for t in tasks}
    for r in episodes: check(r,by_id[r['seed']],tok,cfg)
    model.save_pretrained(dest/'adapter',safe_serialization=True)
    (dest/'validated.json').write_text(json.dumps(dict(steps=total,delta=delta,tokens=sum(s['tokens'] for s in stats))))
if __name__=='__main__': main(*sys.argv[1:])
