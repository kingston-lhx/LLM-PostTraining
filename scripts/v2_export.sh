#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2
root=outputs/v2
mkdir "$root/exports"
trap 'echo $? >"$root/exports/exit"' EXIT
for a in A3 A4; do
 for i in {1..60}; do
  if [[ -s $root/$a/validated.json ]]; then break; fi
  if [[ -f $root/agent_queue/exit ]]; then exit 2; fi
  sleep 60
 done
 python -m evaluation.v2_merge_agent "$a"
done
