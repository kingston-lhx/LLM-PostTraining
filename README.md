# LLM-PostTraining · 数学推理与多轮工具学习

目标是在单张 A100 80GB 上追踪从示范学习到可验证策略优化的全过程。正式实验完成状态以 [运行记录](PROJECT_STATUS.md) 和 [报告](FINAL_REPORT.md) 为准。早期诊断与正式结果分开报告。

## 架构与数据流

```mermaid
flowchart LR
 O[OpenR1 Math] --> S[LoRA SFT] --> M[合并 Qwen3 1.7B]
 D[DeepScaleR 清洗与筛选] --> R[SGLang 分组采样]
 M --> R --> V[格式与数学验证]
 V --> F{保留该组}
 F -->|补采| R
 F -->|计算优势| A[FSDP2 Actor]
 A -->|同步新权重| R
 A --> C[检查点合并] --> B[冻结数学评测]
 M --> T[Inventory 工具环境] --> G[带动作掩码的 GRPO]
 G --> I[独立库存任务]
```

数据构建见 src/data/prepare_reasoning_sft.py、prepare_deepscaler.py、screen_deepscaler.py。SFT 有 800 条训练和 80 条验证，正式 RL 为 457/91。离线筛题改变难度分布，不能用训练分数估计泛化。evaluation/freeze.py 对训练与调试数据做字符级去重，原题改写和预训练污染仍可能存在。测试集只作最终评测。

## 学习目标

- SFT 在示范答案上最小化负对数似然。src/data/collator.py 处理标签，src/sft/train.py 训练 LoRA，增量为 αBA/r。配置 r=16、α=32，覆盖注意力和 MLP，长度 2048，累积 8 次，学习率 1e-4，1 epoch。
- src/rl/advantage.py 用同题多条轨迹的均值与总体标准差计算 A=(R−μ)/(σ+ε)。正式训练使用 verl 自身的 GRPO 实现，标准差约定可不同。同分组梯度信号为零。
- src/rl/grpo_loss.py 计算 r=exp(logπ−logπ_old)，最小化 −min(rA,clip(r,0.8,1.2)A)，支持参考策略 KL。正式实验关闭 KL loss 和奖励 KL。每批一次更新时初始比率接近 1，零裁剪率不能证明没有更新。
- src/rewards/dapo_reward.py 要求结束思考，提取最终 boxed 表达式后由 Math Verify 验证，得到二值 acc。E3 的 R=acc−0.5×max(0,L−6144)/2048，L≤8192。先按 acc 组内方差筛选，再以 R 计算优势，防止纯长度差异使全错组入选。这是 DAPO-inspired GRPO，未复现完整 DAPO。

## 单卡训练与诊断

FSDP2 管理参数与梯度，单卡没有跨卡分片收益。关闭 CPU Offload 减少主机传输，梯度检查点以重算换显存。SGLang 同步 rollout 使用 FlashInfer，KV cache 随并发与上下文增长。2 题 × 4 条，micro batch 1，生成并发 8，模型上限 9216，批 token 上限 16384。观察保留显存与已分配显存时要区分缓存。容器内存上限 120 GiB。

|长度|二值正确率|有效组|触顶|生成 token|
|---|---:|---:|---:|---:|
|4096|39.58%|8.33%|45.83%|144102|
|8192|58.33%|41.67%|22.92%|203815|

来源 outputs/length_ablation 下的 metrics_12.json。每种设置仅 12 题各 4 次，延长预算同时增加约 41.4% 生成量。历史 GSM8K 200 题严格评分 SFT 88%、GRPO-10 85.5%，见 outputs/evaluation/gsm8k_summary.csv，不与新协议混排。

E1 无筛选，E2 筛选，E3 筛选加长度惩罚。均从 SFT 开始，prompt 512，回答 8192，学习率 1e-6，100 步，每 50 步仅保存权重。E2/E3 每步最多采 32 批，最多遍历 6 轮。原始生成成本包含拒绝组和溢出组。perf/total_num_tokens 含提示词且遗漏拒绝样本。单轮 DataProto 未保留实际停止原因。matched_prefix 表示累计生成量未超过 E1 的最大更新步，缺少该步权重时无法做严格等预算性能对比。

## 多轮交互

```mermaid
sequenceDiagram
 participant M as Qwen3
 participant E as Inventory
 M->>E: lookup 商品 ID
 E-->>M: 数量与单价
 M->>E: calc 整数表达式
 E-->>M: 计算结果
 M->>E: FINAL 整数
 E-->>M: 轨迹奖励与组内优势
```

src/agent/env.py 生成隐藏表，按种子划分训练、验证与独立测试。仅允许受限整数 AST 运算，不执行通用 Python。限制 64 字符、32 个 AST 节点、中间值绝对值 10⁹、5 轮及 180 秒交互期限。超时在调用边界检查。工具协议见 configs/inventory.yaml。答案正确得 0.6，完成查询并答对另得 0.35，合法查询且无错误另得 0.05，无效、重复、超过两次调用分别扣 0.1、0.04、0.03。过程分可能鼓励只查不答，需同时看任务成功率。

标准 verl PPO Trainer 配置 GRPO，沿用 SGLang response_mask。环境观察可进入注意力上下文，不能进入策略损失。训练保留消息、token ID、动作掩码。独立测试以相同协议比较 Base、SFT、RL，64 题贪心解码，每轮最多 192 token。训练与评测的最大生成预算不同。

## 环境与复现

服务器已有 Python 3.11、Torch 2.8.0+cu128、Transformers 4.56.1、verl 0.6.0、SGLang 0.5.2、Ray 2.61.0、CUDA Toolkit 12.8。版本快照 outputs/agent/versions.txt。新环境先安装匹配 CUDA 的 Torch，再按快照安装其余依赖。需要本地模型、数据、third_party/verl-v0.6.0 和 dapo_import 链接。以下命令仅供空白输出目录复现，运行中勿重复启动。

```bash
cd /root/gpufree-data/LLM-PostTraining
export PATH=/root/gpufree-data/envs/verl-rl/bin:$PATH
export PYTHONPATH=$PWD HF_HUB_OFFLINE=1
python -m pytest -q tests
# 已有合并 SFT 时跳过
bash scripts/train_reasoning_sft.sh
python -m src.utils.merge_sft
# 全新副本使用已准备好的数据与 SFT，首先确保有充足磁盘
nohup bash scripts/reproduce.sh >reproduce.log 2>&1 </dev/null &
# 现有目录仅复核结果
python -m evaluation.verify_delivery

```

数学评测统一 Base 模板、thinking、4096 上限与严格验证。各 200 题 greedy，另对各 32 题每题抽 4 次，温度 0.7。pass@k=1−C(n−c,k)/C(n,k)，逐题计算再平均。记录实际停止原因、输出 token 和批次耗时。未来需扩大题量、增加训练种子和等预算检查点，并评估更复杂环境中的长程信用分配。

## 结果导航

|实验|GSM8K 贪心|MATH-500 贪心|训练生成 token|
|---|---:|---:|---:|
|Base|83%|54%|—|
|SFT|88.5%|67%|—|
|E1|88.5%|70%|4,058,737|
|E2|88.5%|68.5%|12,970,787|
|E3|89%|71.5%|13,064,851|

每套为冻结的 200 题子集。E3 相对 SFT 的 MATH-500 配对检验 p≈0.163，采样子集 pass@1 反而低 3.13 个百分点。动态筛选增加解码开销，不能仅按更新步数评价效率。详见 [训练、消融与错误分析](docs/RLVR_RESULTS.md)。

![训练曲线](docs/figures/training.png)

[Agent 实验](docs/AGENT_RESULTS.md) 完成 3 步更新验证和独立的 20 步训练。64 个新库存任务中 Base 成功 21 个，SFT 与 RL 均成功 64 个，未观察到增益。正式使用 v2 目录和 models/Inventory-RL-v2。

[面试手册](docs/INTERVIEW_GUIDE.md) · [简历描述](docs/RESUME_PROJECT.md) · [验收报告](FINAL_REPORT.md)

安装时可在独立的 Python 3.11 环境中执行 python -m pip install -r outputs/agent/versions.txt，需提供兼容 CUDA 的包源及已有的本地依赖。该快照只含固定版本的发行包，不包含本地路径、凭据或服务配置，未做全新环境重装测试。复现实验前需准备 data/processed 的筛选数据、data/raw/gsm8k/main/test-00000-of-00001.parquet、data/benchmarks/math500.jsonl 与 SFT 模型。已冻结题单可直接使用。正式运行使用分阶段队列，scripts/reproduce.sh 为收尾整合入口，不包含旧会话 PID。

## V2 专项审计与泛化验证

[阶段报告](FINAL_REPORT_V2.md) · [运行记录](PROJECT_STATUS_V2.md) · [源码审计](docs/V2_CODE_AUDIT.md) · [训练诊断](docs/V2_TRAINING_DIAGNOSIS.md) · [数学评测](docs/V2_RLVR_RESULTS.md) · [多工具任务](docs/V2_AGENT_RESULTS.md) · [资源估算](docs/V2_RESOURCES.md)

V1 的 Inventory-RL-v2 是旧任务修正版，与本节仓储实验证据分开。V2 已复核 300 步日志、完成开发集校准和 AIME 2025 文本版补充评测。A3/A4 和 E4/E5 均已完成正式训练、权重导出与冻结评测。

![开发集校准](docs/figures/v2/dev.png)

开发集 36 题，Base 26 题成功、SFT 16 题成功。SFT 的子目标完成率反而更高，需要把订单终局和局部工具行为分开评价。正式 96 题 IID 上 SFT 57 题成功，两组 RL 均 59 题成功。96 题 OOD 上四组均未成功。AIME 固定 4096 上限，五模型共 150 条输出中 131 条触顶，最高仅 4/30。

### 只读核验与复现

~~~bash
cd /root/gpufree-data/LLM-PostTraining
export PATH=/root/gpufree-data/envs/verl-rl/bin:$PATH
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2
sha256sum -c outputs/v2/calibration/frozen.sha256
python -m pytest -q tests
python -m evaluation.v2_replay
bash scripts/v2_budget.sh E4 preview
bash scripts/v2_budget.sh E5 preview
~~~

图表与派生表重建命令为 python -m evaluation.v2_diagnose、python -m evaluation.v2_compare、python -m evaluation.v2_dev_report，在独立副本运行以保留历史。任务生成入口 python -m src.v2.tasks 仅用于全新 data/v2 目录。多轮校准脚本 scripts/v2_calibration.sh 和 AIME 脚本 scripts/v2_aime.sh 分别需要现有模型及原始数据，使用空白输出目录。正式队列 scripts/v2_queue.sh 默认禁止训练。运行开销、阶段门禁和归档候选见资源说明。

### V2 正式对照

|方法|更新步|全部响应 token|非零梯度步|GSM8K / MATH-500 贪心|
|---|---:|---:|---:|---|
|E1|100|4,058,737|54|88.5% / 70%|
|E2|100|12,970,787|100|88.5% / 68.5%|
|E3|100|13,064,851|100|89% / 71.5%|
|E4|32|4,200,321|32|88% / 68.5%|
|E5|39|4,178,386|39|89% / 67.5%|

E4/E5 在首次完整更新边界分别超出目标 3.49% 和 2.95%。响应 token 预算近似相同，更新成本和实际 FLOPs 仍可不同。未发现稳定的数学泛化收益。

![预算与准确率](docs/figures/v2/endpoints.png)

![正式 Agent 评测](docs/figures/v2/agent_official.png)

A3 与 A4 相对 SFT 的 IID 成功率差均为 +2.08 个百分点，配对 95% 区间跨零。OOD 四组 384 条轨迹均在第二轮提交多个调用，严格协议一次只接受一个。恢复机会为零时按缺失解读。测试后未调参。

[最终验收](FINAL_REPORT_V2.md) · [第三方源码固定版本](docs/THIRD_PARTY.md) · [正式训练与资源](docs/V2_RESOURCES.md) · [聚合结果](docs/results_v2/)

原始数据和权重保留在服务器，Git 只跟踪源码、文档、图表和聚合表。现有运行可在项目根目录用 python -m evaluation.v2_warehouse_audit 核查参考路径，用 python scripts/check_index.py 核查 Git 索引。新副本的训练需先恢复依赖、预处理数据、V1 日志和模型，使用独立输出目录。主队列负责训练与模型评测，Agent 合并使用 scripts/v2_export.sh，轨迹重放使用 evaluation.v2_agent_results，最终核验使用 scripts/v2_final_check.sh 并指定未使用的输出名。
