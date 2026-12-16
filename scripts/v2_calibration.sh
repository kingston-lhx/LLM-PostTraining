#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=/root/gpufree-data/envs/verl-rl/bin:$PATH HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
d=outputs/v2/calibration
mkdir "$d"
trap 'echo $? >"$d/exit"; date -Is >"$d/end"' EXIT
echo $$ >"$d/pid"
date -Is >"$d/start"
cp configs/v2.yaml "$d/"
sha256sum configs/v2.yaml data/v2/protocol_v2.json src/v2/{tasks,rollout,warehouse,verify}.py evaluation/v2_agent.py >"$d/frozen.sha256"
for a in A2 A1; do
 [[ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -lt 1500 ]]
 CUDA_VISIBLE_DEVICES=0 python -m evaluation.v2_agent --arm "$a" --split dev --out "$d/$a" >"$d/$a.log" 2>&1
done
