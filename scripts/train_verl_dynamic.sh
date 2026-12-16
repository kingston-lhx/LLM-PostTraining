#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=0
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

ROOT="$PWD"
MODEL="$ROOT/models/Qwen3-1.7B-SFT"
DATA="$ROOT/data/processed"
OUTPUT="$ROOT/checkpoints/reasoning_grpo/verl_smoke"

export PYTHONPATH="$ROOT/third_party/dapo_import:$PYTHONPATH"

VERL_CONFIG=$(python -c 'import verl; from pathlib import Path; print(Path(verl.__file__).parent / "trainer/config")')

python -m recipe.dapo.main_dapo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.train_files="$DATA/deepscaler_grpo_debug.parquet" \
    data.val_files="$DATA/deepscaler_grpo_val.parquet" \
    data.train_batch_size=1 \
    data.max_prompt_length=512 \
    data.max_response_length=4096 \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    data.dataloader_num_workers=0 \
    data.shuffle=False \
    +data.apply_chat_template_kwargs.enable_thinking=True \
    actor_rollout_ref.model.path="$MODEL" \
    actor_rollout_ref.model.lora_rank=0 \
    actor_rollout_ref.model.use_remove_padding=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    +actor_rollout_ref.model.override_config._attn_implementation=sdpa \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.fsdp_config.offload_policy=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=1 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=False \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.clip_ratio=0.2 \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
    actor_rollout_ref.ref.strategy=fsdp2 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.mode=sync \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.30 \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.max_num_seqs=4 \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=flashinfer \
    reward_model.enable=False \
    custom_reward_function.path="$ROOT/src/rewards/verl_reward.py" \
    custom_reward_function.name=compute_score \
    trainer.critic_warmup=0 \
    trainer.logger='["console"]' \
    trainer.project_name=LLM-PostTraining \
    trainer.experiment_name=reasoning_grpo_smoke \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.val_before_train=False \
    trainer.total_epochs=1 \
    trainer.total_training_steps=2 \
    trainer.save_freq=-1 \
    trainer.test_freq=-1 \
    trainer.resume_mode=disable \
    trainer.default_local_dir="$OUTPUT" \
    ray_kwargs.ray_init.num_cpus=4 \
    "hydra.searchpath=[file://$VERL_CONFIG]" \
    data.train_files="$DATA/deepscaler_grpo_train_screened.parquet" \
    data.val_files="$DATA/deepscaler_grpo_val_screened.parquet" \
    data.train_batch_size=1 \
    data.gen_batch_size=1 \
    data.shuffle=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=1 \
    algorithm.filter_groups.enable=True \
    algorithm.filter_groups.metric=seq_reward \
    algorithm.filter_groups.max_num_gen_batches=12 \
    reward_model.reward_manager=dapo \
    reward_model.overlong_buffer.enable=False \
    custom_reward_function.path="$ROOT/src/rewards/math_verify_reward_v2.py" \
    trainer.total_training_steps=2 \
    trainer.save_freq=-1 \
    trainer.test_freq=-1 \
    trainer.experiment_name=reasoning_dynamic_smoke \
    trainer.default_local_dir="$ROOT/checkpoints/reasoning_grpo/dynamic_smoke" \
    "$@"
