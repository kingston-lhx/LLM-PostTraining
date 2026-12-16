import torch
from types import SimpleNamespace
from src.v2.train import update,logps

class Tiny(torch.nn.Module):
    device='cpu'
    def __init__(self):
        super().__init__()
        self.table=torch.nn.Parameter(torch.zeros(9,9))
    def forward(self,input_ids,logits_to_keep,use_cache):
        return SimpleNamespace(logits=self.table[input_ids[:,logits_to_keep]])

def test_causal_update_observations_and_grouping():
    model=Tiny()
    opt=torch.optim.SGD(model.parameters(),lr=.1)
    rows=[dict(ids=[1,a,4,5,b],mask=[0,1,0,0,1],seed=7,metrics={'outcome':float(a==2)})
          for a,b in [(2,6),(3,7),(3,7),(2,6)]]
    s=update(model,opt,rows,'outcome',1.,1.)
    assert s['grad']>0 and model.table[1,2]>0 and model.table[5,6]>0
    assert model.table[1,3]<0 and model.table[5,7]<0
    assert not model.table[[2,3,4]].any()
    assert not model.table.grad[[2,3,4]].any()
