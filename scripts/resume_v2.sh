#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export PATH=/root/gpufree-data/envs/verl-rl/bin:$PATH
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 TORCH_CUDA_ARCH_LIST=8.0
d=outputs/agent_v2
stage=waiting
note(){ echo "$(date -Is) Agent $stage $*" | tee -a PROJECT_STATUS.md; }
trap 'rc=$?; echo "$rc" >outputs/agent_v2/resume.exit; note "exit=$rc，详见 outputs/agent_v2/resume.log 和阶段日志"' EXIT
train(){
 stage=$1
 note "开始 $2 步"
 [[ ! -e checkpoints/inventory_$1 ]]
 [[ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -lt 1500 ]]
 mkdir "$d/$1"
 bash scripts/agent_v2_train.sh "$1" "$2" --cfg job >"$d/$1/config.yaml"
 bash scripts/agent_v2_train.sh "$1" "$2" >"$d/$1/train.log" 2>&1
 pid=$(grep -aoE 'TaskRunner pid=[0-9]+' "$d/$1/train.log" | tail -1 | cut -d= -f2 || true)
 if [[ -n $pid ]]; then cp /tmp/ray/session_latest/logs/worker-*-"$pid".out "$d/$1/worker.out" || true; fi
 python -m evaluation.check_agent_v2 "$1" "$2"
 note "梯度、轨迹及参数差异通过"
 sleep 45
}
python -m evaluation.check_agent_v2 v2smoke 3
train v2formal 20
stage=merge
[[ ! -e models/Inventory-RL-v2 ]]
python -m verl.model_merger merge --backend fsdp --local_dir checkpoints/inventory_v2formal/global_step_20/actor --target_dir models/Inventory-RL-v2
for stage in base sft rl; do
 case $stage in
 base) m=Qwen3-1.7B;;
 sft) m=Qwen3-1.7B-SFT;;
 rl) m=Inventory-RL-v2;;
 esac
 python -m evaluation.agent models/$m "$d/$stage.jsonl" >"$d/$stage.log" 2>&1
 test "$(wc -l <"$d/$stage.jsonl")" = 64
done
python -m evaluation.agent
