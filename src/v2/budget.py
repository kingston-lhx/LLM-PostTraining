"""Count responses including rejected and overflow groups, stop only on a complete update."""
from pathlib import Path
import json
from src.rl.sample_cost import record

class Budget:
    def __init__(self,target):
        if type(target)!=int or target<1: raise ValueError('target')
        self.target=target
        self.total=0
        self.closed=0
        self.pending=0
        self.previous=0

    def add(self,step,lengths):
        if step!=self.closed+1 or self.previous>=self.target: raise ValueError('order')
        if len(lengths)!=8 or any(type(x)!=int or not 1<=x<=8192 for x in lengths):
            raise ValueError('invalid generation lengths')
        self.total+=sum(lengths)
        self.pending+=1

    def boundary(self,step):
        if step!=self.closed+1 or not self.pending: raise ValueError('missing batch')
        done=self.total>=self.target
        self.closed=step
        self.pending=0
        self.previous=self.total
        return done

    def record(self,batch,root,step):
        dest=Path(root).parent
        record(batch,dest,step)
        lengths=batch.batch['attention_mask'][:,-batch.batch['responses'].shape[1]:].sum(-1)
        self.add(step,lengths.tolist())

    def select(self,batch,root,step):
        dest=Path(root).parent
        record(None,dest,step,batch.non_tensor_batch['uid'])
        done=self.boundary(step)
        with (dest/'budget.jsonl').open('a') as f:
            print(json.dumps(dict(step=step,total=self.total,delta=self.total-self.target,stop=done)),file=f)
        return done
