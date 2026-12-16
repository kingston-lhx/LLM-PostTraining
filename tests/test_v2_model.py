"""Random tiny CPU model only; no pretrained weights, optimizer or checkpoint."""
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from peft import LoraConfig,get_peft_model
from src.v2.train import logps

def test_adapter_masked_logits_match_dense():
    torch.manual_seed(41)
    model=Qwen3ForCausalLM(Qwen3Config(vocab_size=32,hidden_size=32,intermediate_size=64,
        num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=16))
    model=get_peft_model(model,LoraConfig(r=2,lora_alpha=4,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
    model.eval()
    ids=[1,5,8,7,4,6,9]
    mask=[0,1,1,0,0,1,1]
    sparse=logps(model,ids,mask,.8)
    logits=model(input_ids=torch.tensor([ids[:-1]]),use_cache=False).logits[0].float()/.8
    dense=logits.log_softmax(-1)[[0,1,4,5],[5,8,6,9]]
    torch.testing.assert_close(sparse,dense)
    (-sparse.mean()).backward()
    assert any(p.grad is not None and p.grad.norm()>0 for p in model.parameters() if p.requires_grad)
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
