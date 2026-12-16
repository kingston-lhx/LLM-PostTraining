"""CPU reference for grouped single-outcome policy gradients."""
import torch

def grouped(rewards, uid, mask):
    if mask.ndim!=2 or rewards.shape!=mask.shape or len(uid)!=len(mask):
        raise ValueError('shape')
    if mask.dtype!=torch.bool or not mask.any(1).all() or rewards[~mask].ne(0).any():
        raise ValueError('reward outside actions or empty trajectory')
    with torch.no_grad():
        scores=rewards.sum(1)
        if not scores.isfinite().all(): raise ValueError('score')
        out=torch.zeros_like(scores)
        for key in set(uid):
            idx=[i for i,u in enumerate(uid) if u==key]
            if len(idx)<2: raise ValueError('singleton')
            x=scores[idx]
            out[idx]=(x-x.mean())/(x.std()+1e-6)
        return out[:,None]*mask

def objective(logp,old,ref,adv,mask,clip=.2,beta=0.,dual=3.):
    if any(t.shape!=mask.shape for t in (logp,old,ref,adv)) or mask.dtype!=torch.bool:
        raise ValueError('shape or mask')
    if not mask.any(1).all() or not 0<clip<1 or dual<=1 or beta<0: raise ValueError('invalid batch')
    x,o,f,a=[t.masked_fill(~mask,0) for t in (logp,old.detach(),ref.detach(),adv.detach())]
    if not all(t.isfinite().all() for t in (x,o,f,a)): raise ValueError('nonfinite action')
    ratio=(x-o).clamp(-20,20).exp()
    loss=torch.maximum(-a*ratio,-a*ratio.clamp(1-clip,1+clip))
    loss=torch.where(a<0,torch.minimum(-a*dual,loss),loss)
    if beta:
        d=(f-x).clamp(-20,20)
        loss=loss+beta*(d.expm1()-d)
    return ((loss*mask).sum(1)/mask.sum(1)).mean()
