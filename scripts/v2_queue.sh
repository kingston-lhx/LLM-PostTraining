#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ ${V2_TRAIN_AUTHORIZED:-no} == yes ]] || { echo "Training disabled"; exit 2; }
export PATH=/root/gpufree-data/envs/verl-rl/bin:$PATH PYTHONPATH="$PWD" HF_HUB_OFFLINE=1
d=outputs/v2
exec 9>"$d/authorized.lock"
flock -n 9
[[ $(df --output=avail -BG . | tail -1 | tr -dc '0-9') -ge 32 ]]
mkdir "$d/authorized"
stage=preflight
trap 'rc=$?; echo "$rc" >"$d/authorized/exit"; echo "$(date -Is) V2 $stage exit=$rc" >>PROJECT_STATUS_V2.md' EXIT
echo $$ >"$d/authorized/pid"
date -Is >"$d/authorized/start"
sha256sum -c "$d/calibration/frozen.sha256"
test "$(cat "$d/check03/exit")" = 0
test "$(cat "$d/preview.exit")" = 0
for stage in agent_queue E4 E5; do
 echo "$(date -Is) starting $stage" >>PROJECT_STATUS_V2.md
 [[ ! -e "$d/$stage" ]]
 if [[ $stage == agent_queue ]]; then
  bash scripts/v2_agent.sh
 else
  bash scripts/v2_budget.sh "$stage" train
 fi
 test "$(cat "$d/$stage/exit")" = 0
 echo "$(date -Is) completed $stage" >>PROJECT_STATUS_V2.md
done
stage=analysis
python -m evaluation.v2_compare
