#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

LIMIT="${1:-200}"

for MODEL in \
    Qwen3-1.7B \
    Qwen3-1.7B-SFT \
    Qwen3-1.7B-SFT-GRPO-10
do
    python evaluation/eval_reasoning.py \
        --model "models/$MODEL" \
        --name "$MODEL" \
        --limit "$LIMIT"
done
