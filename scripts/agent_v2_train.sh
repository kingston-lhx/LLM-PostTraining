#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TORCH_CUDA_ARCH_LIST=8.0 PYTHONPATH="$PWD" TOKENIZERS_PARALLELISM=false HYDRA_FULL_ERROR=1
export AGENT_OUT="$PWD/outputs/agent_v2/$1"
[[ $2 =~ ^[1-9][0-9]*$ ]]
python -m verl.trainer.main_ppo \
 algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False \
 data.train_files="$PWD/data/processed/inventory_train.parquet" data.val_files="$PWD/data/processed/inventory_val.parquet" \
 data.train_batch_size=2 data.max_prompt_length=1024 data.max_response_length=1024 \
 data.return_raw_chat=True data.dataloader_num_workers=0 +data.apply_chat_template_kwargs.enable_thinking=False \
 actor_rollout_ref.model.path="$PWD/models/Qwen3-1.7B-SFT" actor_rollout_ref.model.use_remove_padding=False \
 +actor_rollout_ref.model.override_config._attn_implementation=sdpa actor_rollout_ref.model.enable_gradient_checkpointing=True \
 actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.offload_policy=False \
 actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.ppo_mini_batch_size=2 \
 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.use_torch_compile=False \
 actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.actor.entropy_coeff=0 \
 actor_rollout_ref.ref.strategy=fsdp2 actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
 actor_rollout_ref.rollout.name=sglang actor_rollout_ref.rollout.mode=sync actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
 actor_rollout_ref.rollout.gpu_memory_utilization=0.30 actor_rollout_ref.rollout.n=4 \
 actor_rollout_ref.rollout.max_num_seqs=8 actor_rollout_ref.rollout.max_model_len=2048 \
 actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
 +actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=flashinfer \
 actor_rollout_ref.rollout.multi_turn.enable=True actor_rollout_ref.rollout.multi_turn.max_assistant_turns=5 \
 actor_rollout_ref.rollout.multi_turn.tool_config_path="$PWD/configs/inventory.yaml" \
 custom_reward_function.path="$PWD/src/agent/register.py" custom_reward_function.name=compute_score \
 reward_model.reward_manager=inventory trainer.logger='["console"]' trainer.project_name=Inventory \
 trainer.experiment_name="$1" trainer.n_gpus_per_node=1 trainer.nnodes=1 trainer.val_before_train=False \
 trainer.total_epochs=1 trainer.total_training_steps="$2" trainer.save_freq="$2" trainer.test_freq=-1 \
 trainer.resume_mode=disable trainer.default_local_dir="$PWD/checkpoints/inventory_$1" \
 'actor_rollout_ref.actor.checkpoint.save_contents=[model]' 'actor_rollout_ref.actor.checkpoint.load_contents=[model]' \
 ray_kwargs.ray_init.num_cpus=4 "${@:3}"
