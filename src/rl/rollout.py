import torch


@torch.inference_mode()
def group_rollout(
    model,
    tokenizer,
    messages,
    group_size=4,
    max_new_tokens=2048,
    temperature=0.8,
    top_p=0.95,
    top_k=20
):
    model.eval()

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True
    )

    inputs = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False
    ).to(model.device)

    prompt_length = inputs["input_ids"].shape[1]

    outputs = model.generate(
        **inputs,
        do_sample=True,
        num_return_sequences=group_size,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True
    )

    response_ids = outputs[:, prompt_length:]

    eos_ids = model.generation_config.eos_token_id

    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]

    eos_ids = set(eos_ids or [])

    results = []

    for tokens in response_ids:
        ids = tokens.tolist()

        finished = False

        for index, token in enumerate(ids):
            if token in eos_ids:
                ids = ids[:index + 1]
                finished = True
                break

        while ids and ids[-1] == tokenizer.pad_token_id:
            ids.pop()

        response = tokenizer.decode(
            ids,
            skip_special_tokens=True
        )

        results.append({
            "response": response,
            "num_tokens": len(ids),
            "finished": finished,
            "truncated": (
                not finished
                and len(ids) >= max_new_tokens
            )
        })

    return results
