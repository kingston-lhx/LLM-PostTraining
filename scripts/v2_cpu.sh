#!/bin/bash
set -eu
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2
d=outputs/v2/$1
mkdir "$d"
trap 'echo $? >"$d/exit"; date -Is >"$d/end"' EXIT
echo $$ >"$d/pid"
date -Is >"$d/start"
python -m pytest -q tests/test_v2*.py >"$d/tests.log" 2>&1
python -m evaluation.v2_diagnose >"$d/diagnosis.log" 2>&1
