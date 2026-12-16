#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
exec 9>outputs/formal/queue.lock
flock -n 9
echo $$ >outputs/formal/queue.pid
trap 'echo $? >outputs/formal/queue.exit' EXIT
for exp in baseline dynamic combined; do
 if [[ $exp == baseline ]]; then
    while kill -0 68320 2>/dev/null; do sleep 90; done
    cp -n /tmp/ray/session_latest/logs/worker-*-69506.out outputs/formal/baseline.worker || true
 else
    sleep 60
    bash scripts/run_meter.sh "$exp"
 fi
 d=checkpoints/reasoning_grpo/formal_$exp
 test -s "$d/global_step_100/actor/model_world_size_1_rank_0.pt"
 echo "$(date -Is) $exp checkpoint ready" | tee -a PROJECT_STATUS.md
done
