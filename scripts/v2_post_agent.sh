#!/bin/bash
set -eu
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2
d=outputs/v2/agent_recheck
mkdir "$d"
trap 'echo $? >"$d/exit"' EXIT
for i in {1..60}; do
 if [[ -s outputs/v2/agent_queue/exit ]]; then break; fi
 sleep 60
done
test "$(cat outputs/v2/agent_queue/exit)" = 0
python -m evaluation.v2_agent_results >"$d/result.log" 2>&1
