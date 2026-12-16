#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

bash scripts/train_verl_dynamic.sh \
    algorithm.filter_groups.metric=acc \
    reward_model.overlong_buffer.enable=True \
    reward_model.overlong_buffer.len=1024 \
    reward_model.overlong_buffer.penalty_factor=0.5 \
    reward_model.overlong_buffer.log=True \
    custom_reward_function.path="$PWD/src/rewards/dapo_reward.py" \
    trainer.experiment_name=reasoning_overlong_smoke \
    trainer.default_local_dir="$PWD/checkpoints/reasoning_grpo/overlong_smoke" \
    "$@"
