#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=/root/gpufree-data/envs/verl-rl/bin:$PATH
export PYTHONPATH="$PWD/outputs/v2/extension:$PWD"
case "$1" in E4) mode=dynamic;; E5) mode=combined;; *) exit 2;; esac
d=outputs/v2/$1
opts=(algorithm.filter_groups.max_num_gen_batches=32 trainer.total_epochs=6 trainer.save_freq=100
      trainer.experiment_name="budget_$1" trainer.default_local_dir="$PWD/$d/weights"
      actor_rollout_ref.actor.optim.lr_scheduler_type=constant +data.seed=1)
PYTHONPATH="$PWD/third_party/dapo_import:$PYTHONPATH" python -c 'import recipe; assert "/v2/extension/" in recipe.__file__'
if [[ $2 == preview ]]; then
 bash scripts/train_verl_formal_a100.sh "$mode" "${opts[@]}" --cfg job
 exit
fi
[[ $2 == train && $V2_TRAIN_AUTHORIZED == yes ]]
[[ $(df --output=avail -BG . | tail -1 | tr -dc '0-9') -ge 14 ]]
[[ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -lt 1500 ]]
mkdir "$d"
trap 'echo $? >"$d/exit"; date -Is >"$d/end"' EXIT
date -Is >"$d/start"
echo $$ >"$d/pid"
bash scripts/v2_budget.sh "$1" preview >"$d/config.yaml"
bash scripts/train_verl_formal_a100.sh "$mode" "${opts[@]}" >"$d/train.log" 2>&1
pid=$(grep -aoE 'TaskRunner pid=[0-9]+' "$d/train.log" | tail -1 | cut -d= -f2 || true)
if [[ -n $pid ]]; then cp /tmp/ray/session_latest/logs/worker-*-"$pid".out "$d/worker.out" || true; fi
python -m evaluation.v2_budget "$1"
n=$(cat "$d/verified_step")
python -m verl.model_merger merge --backend fsdp --local_dir "$d/weights/global_step_$n/actor" --target_dir "$d/model" >"$d/merge.log" 2>&1
echo '126cae8731d6424d5e2b376ffd570a59009b52f94e4abd18d728bab728d1aff5  data/benchmarks/frozen.jsonl' | sha256sum -c -
python -m evaluation.benchmark "$d/model" "$d/benchmark" >"$d/benchmark.log" 2>&1
python -c "from evaluation.compare_frozen import validate,Path; validate(Path('$d/benchmark'))"
