#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $V2_TRAIN_AUTHORIZED == yes ]]
export PATH=/root/gpufree-data/envs/verl-rl/bin:$PATH HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
d=outputs/v2/agent_queue
mkdir "$d"
trap 'echo $? >"$d/exit"; date -Is >"$d/end"' EXIT
echo $$ >"$d/pid"
date -Is >"$d/start"
sha256sum -c outputs/v2/calibration/frozen.sha256
for stage in smoke formal; do
 for arm in A3 A4; do
  [[ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -lt 1500 ]]
  python -m src.v2.train "$arm" "$stage" >"$d/$arm-$stage.log" 2>&1
 done
done
for split in iid ood; do
 for arm in A1 A2 A3 A4; do
  python -m evaluation.v2_agent --arm "$arm" --split "$split" --out "$d/$arm-$split" >"$d/$arm-$split.log" 2>&1
 done
done
