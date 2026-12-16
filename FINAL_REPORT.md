# LLM-PostTraining 验收报告

2026-12-16，远程工作目录 /root/gpufree-data/LLM-PostTraining。三组正式训练、五模型数学评测及修正后的 Agent 训练评测已完成。最终审计 outputs/agent_v2/delivery.log 为 PASS。未推送，原有未跟踪文件、模型、失败运行与日志均保留。

## 主要结果

|实验|训练步|生成 token|采样组 / 使用组|二值 acc / 塑形奖励（入选）|GSM8K / MATH-500 贪心|
|---|---:|---:|---:|---|---|
|Base|—|—|—|—|83% / 54%|
|SFT|—|—|—|—|88.5% / 67%|
|E1|100|4,058,737|200 / 200|0.4975 / 0.4975|88.5% / 70%|
|E2|100|12,970,787|618 / 200|0.51125 / 0.51125|88.5% / 68.5%|
|E3|100|13,064,851|640 / 200|0.48875 / 0.29845|89% / 71.5%|

单卡 A100 80GB，Qwen3-1.7B-SFT，verl GRPO，FSDP2 无 CPU Offload，SGLang，train/gen/mini/micro 为 2/2/2/1，每组 4，prompt/response 为 512/8192，lr 1e−6，并发 8，模型长度 9216，批 token 16384。E2/E3 按 acc 筛选，采样上限 32 批、遍历上限 6 轮。E3 末 2048 token 线性惩罚至 0.5。仅借鉴 DAPO 部分机制。三组梯度有限、峰值保留显存约 46.33 GiB。E1 等生成量只能覆盖 E2/E3 前 34/30 步，无对应检查点。

两套数学题各冻结 200 题，另各取 32 题每题 4 抽，合计 3280 条输出。E3 相对 SFT 的 MATH-500 贪心提升 4.5 个百分点，配对 p≈0.163，采样 pass@1 从 78.91% 降到 75.78%。详见 [统计、成本与失败案例](docs/RLVR_RESULTS.md)。

Agent 采用 SFT 起点、1024+1024 上限、5 轮、2×4、学习率 1e−6。3 步验证后另训 20 步，160 条训练轨迹，11 步非零梯度，已验证 FP32 与合并权重变化。独立 64 题 Base 成功 21、SFT 和 RL 均成功 64。无额外收益证据。见 [交互、参数和评测明细](docs/AGENT_RESULTS.md)。

## 模型及证据索引

- models/Qwen3-1.7B 与 models/Qwen3-1.7B-SFT 为起点，历史 models/Qwen3-1.7B-SFT-GRPO-10 未混入正式组。
- checkpoints/reasoning_grpo/formal_{baseline,dynamic,combined}/global_step_{50,100}/actor 存放权重，models/RL-{baseline,dynamic,combined} 为 step 100 合并模型。outputs/formal 下 baseline_config.yaml、baseline.snapshot、dynamic 和 combined 的 config.yaml、train.log、sampling.jsonl、worker.out 及 ablation.csv 记录配置与成本。E1 原终端输出受阻，Worker 100 步和最终标记已核实，原命令退出码不可恢复。E2/E3 与数学评测退出码 0。
- outputs/benchmark 下各模型 predictions.jsonl、metrics.json 及 summary.csv、paired.csv、changes.jsonl 保存逐条输出、成本与配对变化。数据来源和哈希见 data/benchmarks/math500.source 和 outputs/formal/freeze.log。
- checkpoints/inventory_v2{smoke,formal}、models/Inventory-RL-v2、outputs/agent_v2 下的 v2smoke、v2formal、resume.log、resume.exit、base.jsonl、sft.jsonl、rl.jsonl、results.csv 为正式 Agent 证据。初版漏记调用和 v2 验收路径错误均已修复并保留历史，最终退出码 0。
- 51 项测试通过，唯一警告为 pynvml 弃用，见 outputs/agent_v2/tests.log。运行期间容器无 OOM kill，缓存占用曾达到内存上限。最终磁盘仅余约 5.8 GiB，禁止在原目录直接重复落盘。GPU 已空闲，未释放或重启服务器。

## 修改与复现

新增的主要文件按职责列出。原始 verl 代码未修改。

|职责|路径|
|---|---|
|采样成本与训练|src/rl/sample_cost.py，scripts/build_meter.py、run_meter.sh、formal_queue.sh、after_formal.sh、watch_runs.py|
|数学评测与分析|configs/benchmark.yaml，scripts/benchmark.sh，evaluation/{formal,freeze,benchmark,compare_frozen,audit_results}.py|
|工具、奖励与动作重放|src/agent/{env,tool,manager,register,data}.py，configs/inventory.yaml|
|多轮实验|scripts/agent_v2_train.sh、agent_v2_queue.sh、resume_v2.sh，evaluation/agent.py、check_agent_v2.py|
|验证与复现|tests/test_inventory.py、tests/integration/test_inventory_verl.py，scripts/reproduce.sh，evaluation/verify_delivery.py|
|报告|README.md、PROJECT_STATUS.md、FINAL_REPORT.md、docs 下的面试、简历、RLVR 和 Agent 分析及 figures|

现有目录可以只读核验。全新副本的环境、数据准备及完整命令见 [README](README.md)。不重新训练已有 SFT 或正式模型。新整合脚本已检查语法，各阶段使用独立队列实际跑通，未在空白机器重跑整套流程。

~~~bash
cd /root/gpufree-data/LLM-PostTraining
export PATH=/root/gpufree-data/envs/verl-rl/bin:$PATH
CUDA_VISIBLE_DEVICES='' python -m pytest -q tests
python -m evaluation.verify_delivery
~~~

## 仍有限制

仅有单卡、单次训练种子、子集评测。E1 缺失逐组活跃率和原始退出码，单轮后端未透传真实停止原因。仅保存模型，无法精确恢复优化器。无严格等预算检查点。AIME 未运行。Agent 使用固定模板和有界整数语法，未检验跨工具泛化。未做额外付费实验或环境升级。
