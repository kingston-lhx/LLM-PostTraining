import sys,json,re,math
from pathlib import Path
import torch
from safetensors import safe_open

def check(exp,n):
    folder=Path('outputs/agent_v2')/exp
    data=list(map(json.loads,(folder/'episodes.jsonl').open()))
    assert len(data)==n*8, len(data)
    assert any(r['metrics']['context'] and r['metrics']['turns']>1 and r['metrics']['valid'] for r in data)
    assert all(sum(r['action_mask'])==r['metrics']['generated']>0 for r in data)
    log=(folder/'train.log').read_text(errors='replace')
    if (folder/'worker.out').exists(): log+=(folder/'worker.out').read_text(errors='replace')
    gradients={int(i):float(v) for i,v in re.findall(r'step:(\d+) .*?actor/grad_norm:([^\s]+)',log)}
    assert set(gradients)==set(range(1,n+1)) and all(map(math.isfinite,gradients.values())) and max(gradients.values())>0,gradients
    p=Path(f'checkpoints/inventory_{exp}/global_step_{n}/actor/model_world_size_1_rank_0.pt')
    state=torch.load(p,map_location='cpu',weights_only=False,mmap=True)
    for path in Path('models/Qwen3-1.7B-SFT').glob('*.safetensors'):
        with safe_open(path,framework='pt') as f:
            for k in f.keys():
                if k.endswith('self_attn.q_proj.weight') and k in state:
                    a=state[k]
                    if hasattr(a,'to_local'): a=a.to_local()
                    delta=(a.float()-f.get_tensor(k).float()).abs().max().item()
                    assert math.isfinite(delta)
                    if delta>0:
                        (folder/'validated.json').write_text(json.dumps(dict(steps=n,gradients=gradients,key=k,max_delta=delta)))
                        return
    raise ValueError('No changed q_proj found')
if __name__=='__main__': check(sys.argv[1],int(sys.argv[2]))
