"""CPU-only export. Scores use the frozen SFT+adapter path, not rounded exports."""
import json,sys,torch
from pathlib import Path
from transformers import AutoModelForCausalLM,AutoTokenizer
from peft import PeftModel
from safetensors import safe_open

def merge(name):
    assert name in ['A3','A4']
    root=Path('outputs/v2')/name
    assert json.loads((root/'validated.json').read_text())['steps']==20
    dst=root/'merged'
    dst.mkdir()
    base='models/Qwen3-1.7B-SFT'
    m=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,dtype=torch.float32).eval()
    peft=PeftModel.from_pretrained(m,root/'adapter',is_trainable=False).eval()
    test=torch.tensor([[1,17,25,93,42,37]])
    with torch.inference_mode():
        before=peft(input_ids=test,logits_to_keep=1).logits
        result=peft.merge_and_unload(safe_merge=True).eval()
        after=result(input_ids=test,logits_to_keep=1).logits
        err=(after-before).abs().max().item()
        assert err<.001,err
        result.save_pretrained(dst,safe_serialization=True)
        AutoTokenizer.from_pretrained(base,local_files_only=True).save_pretrained(dst)
    keys=set()
    for p in dst.glob('*.safetensors'):
        with safe_open(p,framework='pt') as f:
            keys.update(f.keys())
            for k in f.keys():
                if k.endswith(('q_proj.weight','v_proj.weight')):
                    assert torch.equal(f.get_tensor(k),result.state_dict()[k])
    assert sum(k.endswith(('q_proj.weight','v_proj.weight')) for k in keys)==56
    (root/'merged_check.json').write_text(json.dumps(dict(dtype='float32',logit_max_abs=err,keys=len(keys))))
    print(name,err)

if __name__=='__main__': merge(sys.argv[1])
