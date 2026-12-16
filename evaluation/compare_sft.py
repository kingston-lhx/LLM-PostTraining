import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer
)
from peft import PeftModel

MODEL_PATH = "models/Qwen3-1.7B"
ADAPTER_PATH = "checkpoints/reasoning_sft/final"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
    local_files_only=True
).to("cuda")

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH
).eval()


def generate(question):
    messages = [{
        "role": "user",
        "content": (
            question
            + "\nPut your final answer in \\boxed{}."
        )
    }]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True
    )

    inputs = tokenizer(
        text,
        return_tensors="pt"
    ).to("cuda")

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=2048,
            do_sample=False
        )

    tokens = outputs[0][
        inputs.input_ids.shape[1]:
    ]

    return tokenizer.decode(
        tokens,
        skip_special_tokens=True
    ), len(tokens)


question = (
    "A shop sells notebooks for $5 each. "
    "John buys 8 notebooks and receives "
    "a 20% discount. How much does he pay?"
)

with model.disable_adapter():
    base_answer, base_tokens = generate(question)

sft_answer, sft_tokens = generate(question)

print("\n===== Base Model =====")
print(base_answer)
print("Generated tokens:", base_tokens)

print("\n===== SFT Model =====")
print(sft_answer)
print("Generated tokens:", sft_tokens)

print("\nExpected answer: 32")
