def encode_sft_example(
    example,
    tokenizer,
    max_length=2048
):
    messages = example["messages"]

    prompt = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True
    )

    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )

    prompt_ids = tokenizer.encode(
        prompt,
        add_special_tokens=False
    )

    input_ids = tokenizer.encode(
        full_text,
        add_special_tokens=False
    )

    prompt_length = len(prompt_ids)

    if input_ids[:prompt_length] != prompt_ids:
        raise ValueError("Prompt token prefix mismatch")

    if len(input_ids) > max_length:
        raise ValueError("Sequence exceeds max_length")

    labels = (
        [-100] * prompt_length
        + input_ids[prompt_length:]
    )

    assert len(labels) == len(input_ids)
    assert any(x != -100 for x in labels)

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels
    }
