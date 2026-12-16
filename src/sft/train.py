import argparse
import json
from pathlib import Path

import torch
import yaml

from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed
)
from peft import LoraConfig, get_peft_model

from src.data.formatter import encode_sft_example
from src.data.collator import SFTDataCollator


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/reasoning_sft.yaml"
    )

    parser.add_argument(
        "--debug",
        action="store_true"
    )

    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    mc = cfg["model"]
    dc = cfg["data"]
    lc = cfg["lora"]
    tc = cfg["training"]

    set_seed(tc["seed"])

    tokenizer = AutoTokenizer.from_pretrained(
        mc["path"],
        local_files_only=True
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    dataset = load_dataset(
        "json",
        data_files={
            "train": dc["train"],
            "validation": dc["validation"]
        }
    )

    def tokenize(example):
        return encode_sft_example(
            example,
            tokenizer,
            max_length=mc["max_length"]
        )

    # 首先验证全部训练样本
    for split in ["train", "validation"]:
        dataset[split] = dataset[split].map(
            tokenize,
            remove_columns=dataset[split].column_names,
            desc=f"Tokenizing {split}"
        )

    print("All dataset samples validated")

    if args.debug:
        dataset["train"] = dataset["train"].select(
            range(32)
        )

        dataset["validation"] = dataset[
            "validation"
        ].select(range(16))

    model = AutoModelForCausalLM.from_pretrained(
        mc["path"],
        dtype=torch.bfloat16,
        attn_implementation=mc["attention"],
        local_files_only=True
    )

    model.config.use_cache = False

    lora_config = LoraConfig(
        r=lc["r"],
        lora_alpha=lc["alpha"],
        lora_dropout=lc["dropout"],
        target_modules=lc["target_modules"],
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(
        model,
        lora_config
    )

    model.print_trainable_parameters()

    output_dir = tc["output_dir"]

    if args.debug:
        output_dir += "_debug"

    training_args = TrainingArguments(
        output_dir=output_dir,

        num_train_epochs=tc["epochs"],
        max_steps=4 if args.debug else -1,

        per_device_train_batch_size=tc["batch_size"],
        per_device_eval_batch_size=1,

        gradient_accumulation_steps=tc[
            "gradient_accumulation_steps"
        ],

        learning_rate=tc["learning_rate"],
        weight_decay=tc["weight_decay"],
        warmup_ratio=tc["warmup_ratio"],
        max_grad_norm=tc["max_grad_norm"],

        bf16=True,
        fp16=False,
        tf32=True,

        gradient_checkpointing=tc[
            "gradient_checkpointing"
        ],

        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },

        optim="adamw_torch",
        lr_scheduler_type="cosine",

        logging_steps=1 if args.debug else tc[
            "logging_steps"
        ],

        eval_strategy="steps",
        eval_steps=4 if args.debug else tc[
            "eval_steps"
        ],

        save_strategy="steps",
        save_steps=4 if args.debug else tc[
            "save_steps"
        ],

        prediction_loss_only=True,
        save_total_limit=2,

        logging_dir=(
            tc["logging_dir"] + "_debug"
            if args.debug
            else tc["logging_dir"]
        ),

        report_to=["tensorboard"],

        seed=tc["seed"],
        data_seed=tc["seed"],

        dataloader_num_workers=2,
        remove_unused_columns=False
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=SFTDataCollator(tokenizer),
        processing_class=tokenizer
    )

    torch.cuda.reset_peak_memory_stats()

    result = trainer.train()

    trainer.save_model(
        f"{output_dir}/final"
    )

    tokenizer.save_pretrained(
        f"{output_dir}/final"
    )

    metrics = result.metrics

    metrics["peak_gpu_memory_gb"] = round(
        torch.cuda.max_memory_allocated() / 1024**3,
        3
    )

    trainer.save_metrics("train", metrics)
    trainer.save_state()

    print(json.dumps(
        metrics,
        indent=2,
        ensure_ascii=False
    ))

    print("SFT Training Completed")


if __name__ == "__main__":
    main()
