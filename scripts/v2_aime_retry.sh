#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=/root/gpufree-data/envs/verl-rl/bin:$PATH HF_HUB_OFFLINE=1 TORCH_CUDA_ARCH_LIST=8.0 CUDA_VISIBLE_DEVICES=0
d=outputs/v2/aime
mkdir "$d/retry1"
trap 'echo $? >"$d/retry1/exit"; date -Is >"$d/retry1/end"' EXIT
echo $$ >"$d/retry1/pid"
date -Is >"$d/retry1/start"
python -m evaluation.v2_aime freeze >"$d/retry1/freeze.log" 2>&1
for m in Qwen3-1.7B Qwen3-1.7B-SFT RL-baseline RL-dynamic RL-combined; do
 [[ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -lt 1500 ]]
 python -m evaluation.v2_aime "$m" >"$d/$m.log" 2>&1
 wc -l "$d/$m.jsonl"
done
python -m evaluation.v2_aime report
