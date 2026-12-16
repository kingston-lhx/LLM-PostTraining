#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=/root/gpufree-data/envs/verl-rl/bin:$PATH HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
d=outputs/v2/$1
mkdir "$d"
trap 'echo $? >"$d/exit"; date -Is >"$d/end"' EXIT
date -Is >"$d/start"
echo $$ >"$d/pid"
CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/test_v2_warehouse.py >"$d/check.log" 2>&1
[[ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -lt 1500 ]]
CUDA_VISIBLE_DEVICES=0 python -m evaluation.v2_agent --arm A2 --split dev --out "$d" >"$d/run.log" 2>&1
