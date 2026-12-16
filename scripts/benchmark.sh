#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export PATH=/root/gpufree-data/envs/verl-rl/bin:$PATH
export HF_HUB_OFFLINE=1 PYTHONPATH="$PWD" TORCH_CUDA_ARCH_LIST=8.0
[[ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -lt 1500 ]]
mkdir outputs/benchmark
for exp in baseline dynamic combined; do
 dst=models/RL-$exp
 [[ ! -e $dst ]]
 python -m verl.model_merger merge --backend fsdp --local_dir checkpoints/reasoning_grpo/formal_$exp/global_step_100/actor --target_dir "$dst" >outputs/benchmark/$exp.merge.log 2>&1
done
for model in Qwen3-1.7B Qwen3-1.7B-SFT RL-baseline RL-dynamic RL-combined; do
 python -m evaluation.benchmark models/$model outputs/benchmark/$model >outputs/benchmark/$model.log 2>&1
 python -c "from evaluation.compare_frozen import validate,Path;validate(Path('outputs/benchmark/$model'))"
done
