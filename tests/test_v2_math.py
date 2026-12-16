import math,numpy as np,pytest,torch
from src.rl.advantage import compute_group_advantage
from src.rl.grpo_loss import grpo_loss
from src.v2.objective import grouped,objective

def test_population_vs_sample_and_broadcast():
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
    uid=['x','y','x','y']
    mask=torch.tensor([[1,0,1],[1,0,0],[1,1,1],[1,0,0]],dtype=torch.bool)
    rewards=torch.tensor([[0.,0,1],[1.,0,0],[0.,0,0],[1.,0,0]])
    a=grouped(rewards,uid,mask)
    real,_=compute_grpo_outcome_advantage(rewards,mask,np.array(uid))
    torch.testing.assert_close(a,real)
    assert a[0,0].item()==pytest.approx(1/math.sqrt(2),abs=2e-6)
    assert not a[1].any() and a[0,1]==0 and a[0,0]==a[0,2]
    assert compute_group_advantage(torch.tensor([[1.,0.]])).tolist()==[[1.,-1.]]
    rewards[0,1]=1
    with pytest.raises(ValueError): grouped(rewards,uid,mask)

@pytest.mark.parametrize('r,a,expected,slope',[(1.5,1,-1.2,0),(.5,-1,.8,0),(.5,1,-.5,-.5),(1.5,-1,1.5,1.5),(1.,1,-1,-1)])
def test_clipping_gradient(r,a,expected,slope):
    x=torch.tensor([[math.log(r)]],requires_grad=True)
    old=torch.zeros_like(x,requires_grad=True)
    advantage=torch.tensor([float(a)],requires_grad=True)
    loss,_=grpo_loss(x,old,old,advantage,torch.ones_like(x),beta=0)
    assert loss.item()==pytest.approx(expected)
    loss.backward()
    assert x.grad.item()==pytest.approx(slope) and old.grad is None and advantage.grad is None

def test_kl_and_mask():
    x=torch.tensor([[0.,0.,0.]],requires_grad=True)
    ref=torch.tensor([[math.log(2),0.,0.]])
    loss,_=grpo_loss(x,x,ref,torch.zeros(1),torch.tensor([[1.,0.,0.]]),beta=1.)
    assert loss.item()==pytest.approx(1-math.log(2))
    loss.backward()
    assert x.grad.tolist()==[[-1.,0.,0.]]

def test_masked_extremes_and_dual():
    x=torch.tensor([[math.log(5),1000.]],dtype=torch.double,requires_grad=True)
    o=torch.zeros_like(x)
    mask=torch.tensor([[True,False]])
    legacy,_=grpo_loss(x,o,o,torch.tensor([-1.]),mask,beta=0.)
    assert not legacy.isfinite()
    y=objective(x,o,o,-torch.ones_like(x),mask)
    assert y.item()==3
    y.backward()
    assert not x.grad.any()
    with pytest.raises(ValueError): objective(x,o,o,o,~torch.ones_like(mask))

def test_finite_difference():
    x=torch.tensor([[.05,.01,-.02],[.03,0.,0.]],dtype=torch.double,requires_grad=True)
    m=torch.tensor([[True,False,True],[True,False,False]])
    o=torch.zeros_like(x)
    assert torch.autograd.gradcheck(lambda z:objective(z,o,o,torch.ones_like(x),m,beta=.02),(x,))
