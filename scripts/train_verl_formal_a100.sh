#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

EXP="${1:?Specify baseline, dynamic or combined}"
shift

case "$EXP" in
    baseline)
        DYNAMIC=False
        OVERLONG=False
        ;;
    dynamic)
        DYNAMIC=True
        OVERLONG=False
        ;;
    combined)
        DYNAMIC=True
        OVERLONG=True
        ;;
    *)
        echo "Unknown experiment: $EXP"
        exit 1
        ;;
esac

bash scripts/train_verl_a100.sh \
    algorithm.filter_groups.enable="$DYNAMIC" \
    reward_model.overlong_buffer.enable="$OVERLONG" \
    trainer.total_training_steps=100 \
    trainer.total_epochs=3 \
    trainer.save_freq=50 \
    trainer.test_freq=-1 \
    trainer.experiment_name="a100_formal_${EXP}" \
    trainer.default_local_dir="$PWD/checkpoints/reasoning_grpo/formal_${EXP}" \
    'actor_rollout_ref.actor.checkpoint.save_contents=[model]' \
    'actor_rollout_ref.actor.checkpoint.load_contents=[model]' \
    "$@"
