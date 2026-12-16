#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export PATH=/root/gpufree-data/envs/verl-rl/bin:$PATH
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 TORCH_CUDA_ARCH_LIST=8.0
d=outputs/agent
stage=waiting
note(){ echo "$(date -Is) Agent $stage $*" | tee -a PROJECT_STATUS.md; }
trap 'rc=$?; echo "$rc" >outputs/agent/exit; note "exit=$rc，详见 outputs/agent/queue.log 和阶段日志"' EXIT
while [[ ! -s outputs/formal/after.exit ]]; do
 kill -0 "$(cat outputs/formal/after.pid)"
 sleep 300
done
test "$(cat outputs/formal/after.exit)" = 0
sleep 60
train(){
 stage=$1
 note "开始 $2 步"
 [[ ! -e checkpoints/inventory_$1 ]]
 [[ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -lt 1500 ]]
 mkdir "$d/$1"
 bash scripts/agent_train.sh "$1" "$2" --cfg job >"$d/$1/config.yaml"
 bash scripts/agent_train.sh "$1" "$2" >"$d/$1/train.log" 2>&1
 pid=$(grep -aoE 'TaskRunner pid=[0-9]+' "$d/$1/train.log" | tail -1 | cut -d= -f2 || true)
 if [[ -n $pid ]]; then cp /tmp/ray/session_latest/logs/worker-*-"$pid".out "$d/$1/worker.out" || true; fi
 python -m evaluation.check_agent "$1" "$2"
 note "梯度、轨迹及参数差异通过"
 sleep 45
}
train smoke 3
train formal 20
stage=merge
[[ ! -e models/Inventory-RL ]]
python -m verl.model_merger merge --backend fsdp --local_dir checkpoints/inventory_formal/global_step_20/actor --target_dir models/Inventory-RL
for stage in base sft rl; do
 case $stage in
 base) m=Qwen3-1.7B;;
 sft) m=Qwen3-1.7B-SFT;;
 rl) m=Inventory-RL;;
 esac
 python -m evaluation.agent models/$m "$d/$stage.jsonl" >"$d/$stage.log" 2>&1
done
python -m evaluation.agent
