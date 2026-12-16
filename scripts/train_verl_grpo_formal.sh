#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

bash scripts/train_verl_grpo.sh \
    data.train_files="$PWD/data/processed/deepscaler_grpo_train.parquet" \
    trainer.total_training_steps=10 \
    trainer.experiment_name=reasoning_grpo_formal \
    trainer.save_freq=10 \
    trainer.default_local_dir="$PWD/checkpoints/reasoning_grpo/verl_formal" \
    'actor_rollout_ref.actor.checkpoint.save_contents=[model]' \
    'actor_rollout_ref.actor.checkpoint.load_contents=[model]' \
    "$@"
