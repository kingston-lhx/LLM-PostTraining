#!/bin/bash
set -eu
export CUDA_VISIBLE_DEVICES=''
trap 'echo $? >outputs/v2/preview.exit' EXIT
for arm in E4 E5; do
 bash scripts/v2_budget.sh "$arm" preview >outputs/v2/$arm.yaml
done
