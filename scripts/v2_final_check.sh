#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=/root/gpufree-data/envs/verl-rl/bin:$PATH CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2
d=outputs/v2/$1
mkdir "$d"
trap 'echo $? >"$d/exit"; date -Is >"$d/end"' EXIT
date -Is >"$d/start"
echo $$ >"$d/pid"
for i in {1..120}; do
 if [[ -s outputs/v2/authorized/exit ]]; then break; fi
 sleep 120
done
test "$(cat outputs/v2/authorized/exit)" = 0
python -m evaluation.v2_accept "$d" >"$d/check.log" 2>&1
python -m pytest -q tests >"$d/tests.log" 2>&1
