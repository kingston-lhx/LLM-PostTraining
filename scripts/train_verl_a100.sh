#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export TORCH_CUDA_ARCH_LIST="8.0"

bash scripts/train_verl_overlong.sh \
    actor_rollout_ref.actor.fsdp_config.offload_policy=False \
    data.train_batch_size=2 \
    data.gen_batch_size=2 \
    data.max_response_length=8192 \
    actor_rollout_ref.actor.ppo_mini_batch_size=2 \
    actor_rollout_ref.rollout.max_num_seqs=8 \
    actor_rollout_ref.rollout.max_model_len=9216 \
    actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
    reward_model.overlong_buffer.len=2048 \
    reward_model.overlong_buffer.penalty_factor=0.5 \
    trainer.experiment_name=a100_8192_smoke \
    trainer.default_local_dir="$PWD/checkpoints/reasoning_grpo/a100_8192_smoke" \
    "$@"
