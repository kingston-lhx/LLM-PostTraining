#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export PATH=/root/gpufree-data/envs/verl-rl/bin:$PATH
stage=formal_queue
status(){ echo "$(date -Is) $stage $*" | tee -a PROJECT_STATUS.md; }
trap 'rc=$?; echo "$rc" > outputs/formal/after.exit; status "exit=$rc，详见 outputs/formal/after.log、queue.log 和各阶段独立日志"' EXIT
while [[ ! -s outputs/formal/queue.exit ]]; do
 kill -0 "$(cat outputs/formal/queue.pid)"
 sleep 180
done
test "$(cat outputs/formal/queue.exit)" = 0
stage=combined
python -m evaluation.formal combined
stage=plots
python -m evaluation.formal charts
status "三组训练通过验收"
stage=benchmark
sleep 60
status "开始合并与独立评测"
bash scripts/benchmark.sh
python -m evaluation.compare_frozen
status "评测通过"
