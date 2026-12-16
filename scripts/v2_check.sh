#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2
d=outputs/v2/$1
mkdir "$d"
trap 'echo $? >"$d/exit"; date -Is >"$d/end"' EXIT
date -Is >"$d/start"
echo $$ >"$d/pid"
sha256sum -c outputs/v2/calibration/frozen.sha256 >"$d/protocol.log"
python -m pytest -q tests >"$d/pytest.log" 2>&1
test "$(cat outputs/v2/calibration/exit)" = 0
python -m evaluation.v2_dev_report >"$d/dev.log" 2>&1
for f in scripts/v2*.sh; do bash -n "$f"; done
python -m compileall -q src/v2 evaluation/v2*.py
