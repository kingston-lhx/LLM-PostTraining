#!/bin/bash
# Run only in a fresh project copy with prepared data, model and recipe.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=/root/gpufree-data/envs/verl-rl/bin:$PATH
export PYTHONPATH="$PWD" TORCH_CUDA_ARCH_LIST=8.0 HF_HUB_OFFLINE=1
for f in outputs/{formal,meter,benchmark,agent_v2} checkpoints/reasoning_grpo/formal_* checkpoints/inventory_v2* models/{RL-*,Inventory-RL-v2}; do
 if [[ -e $f ]]; then echo "Existing run: $f" >&2; exit 2; fi
done
[[ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -lt 1500 ]]
mkdir -p outputs/formal
trap 'echo $? >outputs/formal/replay.exit' EXIT
echo $$ >outputs/formal/replay.pid
date -Is >outputs/formal/replay.start
python -m pytest -q tests >outputs/formal/tests.log
python scripts/build_meter.py
if [[ ! -e data/benchmarks/frozen.jsonl ]]; then python -m evaluation.freeze; fi
echo '126cae8731d6424d5e2b376ffd570a59009b52f94e4abd18d728bab728d1aff5  data/benchmarks/frozen.jsonl' | sha256sum -c -
bash scripts/train_verl_formal_a100.sh baseline --cfg job >outputs/formal/baseline_config.yaml
bash scripts/train_verl_formal_a100.sh baseline >outputs/formal/baseline.log 2>&1
pid=$(grep -aoE 'TaskRunner pid=[0-9]+' outputs/formal/baseline.log | tail -1 | cut -d= -f2 || true)
if [[ -n $pid ]]; then cp /tmp/ray/session_latest/logs/worker-*-"$pid".out outputs/formal/baseline.worker || true; fi
for exp in dynamic combined; do sleep 60; bash scripts/run_meter.sh "$exp"; done
python -m evaluation.formal combined
python -m evaluation.formal charts
sleep 60
bash scripts/benchmark.sh
python -m evaluation.compare_frozen
python -m evaluation.audit_results
if [[ ! -e data/processed/inventory_train.parquet ]]; then python -m src.agent.data; fi
mkdir outputs/agent_v2
sleep 60
bash scripts/agent_v2_queue.sh
python -m evaluation.verify_delivery
