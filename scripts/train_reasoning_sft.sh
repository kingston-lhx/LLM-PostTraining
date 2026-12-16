#!/usr/bin/env bash

set -e

export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1

python -m src.sft.train \
    --config configs/reasoning_sft.yaml \
    "$@"
