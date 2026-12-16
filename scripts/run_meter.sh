#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/outputs/meter:$PWD"
[[ $1 == dynamic || $1 == combined ]]
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64:/usr/lib64:/usr/local/lib
export PATH=/root/gpufree-data/envs/verl-rl/bin:$PATH
PYTHONPATH="$PWD/third_party/dapo_import:$PYTHONPATH" python -c 'import recipe; assert "/outputs/meter/" in recipe.__file__'
opts=(algorithm.filter_groups.max_num_gen_batches=32 trainer.total_epochs=6)
if [[ ${2:-} == preview ]]; then
 bash scripts/train_verl_formal_a100.sh "$1" "${opts[@]}" --cfg job
 exit
fi
prev=baseline
[[ $1 != combined ]] || prev=dynamic
python -m evaluation.formal "$prev"
echo "$(date -Is) $prev 已通过100步及权重校验，准备 $1" >> PROJECT_STATUS.md
d=outputs/formal/$1
[[ ! -e checkpoints/reasoning_grpo/formal_$1 ]]
[[ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -lt 1500 ]]
mkdir "$d"
date -Is > "$d/start"
echo $$ > "$d/pid"
trap 'echo $? > "$d/exit"; date -Is > "$d/end"' EXIT
bash scripts/run_meter.sh "$1" preview > "$d/config.yaml"
bash scripts/train_verl_formal_a100.sh "$1" "${opts[@]}" > "$d/train.log" 2>&1
pid=$(grep -aoE 'TaskRunner pid=[0-9]+' "$d/train.log" | tail -1 | cut -d= -f2 || true)
if [[ -n $pid ]]; then
 cp /tmp/ray/session_latest/logs/worker-*-"$pid".out "$d/worker.out" || true
fi
