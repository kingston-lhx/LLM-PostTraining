#!/bin/bash
set -eu
export PATH=/root/gpufree-data/envs/verl-rl/bin:$PATH
while kill -0 169162 2>/dev/null; do sleep 30; done
CUDA_VISIBLE_DEVICES='' python -m pytest -q tests >outputs/agent_v2/tests.log 2>&1
[[ $(df --output=avail -BG . | tail -1 | tr -dc '0-9') -ge 20 ]]
bash scripts/agent_v2_queue.sh
