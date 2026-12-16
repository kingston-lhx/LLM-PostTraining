# LLM-PostTraining V2 正式验收报告

2026-12-16，远程目录 /root/gpufree-data/LLM-PostTraining。**训练、正式评测、权重导出及验收完成。** 主队列与所有正式阶段退出码为 0。V1 记录原样保留，V2 只新增独立运行。未追加训练或使用测试成绩调参。

## 结论

1. 在同一批 96 个 IID 任务上，结果奖励 A3 和过程塑形 A4 均成功 59 题，SFT 为 57 题。对 SFT 各改对 4 题、退化 2 题，差值 +2.08 个百分点，配对 95% 区间 [−3.13,7.29]，p=0.6875。不能确认过程奖励提供了额外成功率收益。
2. 四策略 OOD 均为 0/96。全部 384 条轨迹第二轮均尝试一次调用多个工具，触发单调用协议拒绝。独立状态验证器可执行全部任务，OOD 参考解用满 12 轮。模板、错误恢复和收费规则同时改变，无法单独归因。没有按失败案例重调提示或奖励。
3. 固定 100 步时 E3 的 MATH-500 子集点估计最高；相近生成预算下 E4/E5 均低于 E1。动态筛选提供了更多有区分度的组，却没有在这批题上显示稳定的单位生成成本收益。近似响应预算不代表 GPU FLOPs 相同。

## Agent 训练与评测

SFT 起点，rank 8 的 q/v LoRA，固定 1e−5，每步两题各四条，温度 0.8，12 轮，每轮最多 128 个动作 token。A3 按终局成功优化，A4 增加经验证的进度及错误、重复、非法修改与超限惩罚。两组先分别完成 3 步 Smoke，再独立从 SFT 开始 20 步。

|正式组|非零梯度步|训练动作 token|累计步秒数|最大参数变化|IID 成功|OOD 成功|
|---|---:|---:|---:|---:|---:|---:|
|A1 Base|—|—|—|—|57/96|0/96|
|A2 SFT|—|—|—|—|57/96|0/96|
|A3|14/20|35852|323.67|1.3843e−4|59/96|0/96|
|A4|17/20|34965|312.53|1.6693e−4|59/96|0/96|

IID 的 SFT 恢复率 27/32，两组 RL 都为 32/32。A3/A4 平均动作量分别 210.75 和 210.78，SFT 为 219.34。四策略 IID 投机代理各 1/96，OOD 均为 0。A2/A3/A4 在 OOD 没有 BUSY 机会，恢复率记为缺失。完整评价定义、指标、错误分布与示例见 [Agent 实验报告](docs/V2_AGENT_RESULTS.md)。

模型位于 outputs/v2/{A3,A4}/{adapter,merged}，正式推理使用原 SFT 加适配器，另外导出 FP32 权重。两组 smoke 和正式参数变化、优势及原始轨迹保存在各组 validated.json、steps.jsonl 和 episodes.jsonl。CPU 验证器重新计算每条奖励与动作掩码，核验 368 条训练轨迹、768 条测试轨迹。首轮汇总对全空恢复率的类型检查失败，显式匹配缺失值后通过，原始测试轨迹未变。

## RLVR 数学实验

统一 8192 回答上限、2×4、SFT 起点、1e−6 恒定学习率、FSDP2 与 SGLang。所有入选和被拒绝的采样都计费。每套数学题固定 200 题 greedy，另取各 32 题 4 抽，E4/E5 新增 1312 条完整预测。

|组|步数 / 非零梯度步|响应 token|累计步秒数|GSM8K|MATH-500|
|---|---|---:|---:|---:|---:|
|E1|100 / 54|4058737|6210.86|88.5%|70%|
|E2|100 / 100|12970787|14739.46|88.5%|68.5%|
|E3|100 / 100|13064851|15022.40|89%|71.5%|
|E4|32 / 32|4200321|4848.52|88%|68.5%|
|E5|39 / 39|4178386|4984.78|89%|67.5%|

E4 前一边界 3940740，最终超 141584（3.49%）；E5 前一边界 4038729，最终超 119649（2.95%）。E4 与 E5 相对 E1 的 MATH 差分别为 −1.5 和 −2.5 个百分点，95% 区间为 [−7,4] 和 [−8,3]。模型目录 outputs/v2/{E4,E5}/model，原始权重分别位于 weights/global_step_32/actor 和 weights/global_step_39/actor。每组 sampling.jsonl、budget.jsonl、verified.csv、worker.out、benchmark/predictions.jsonl 可追溯。完整采样结果见 [预算对照](docs/V2_RLVR_RESULTS.md)。

## 前期独立审计与开发校准

- 重新对账 V1 三组共 300 步。E1/E2/E3 响应量仍为 4058737、12970787、13064851。E2/E3 采样后真正进入更新的 token 占 35.86% 和 35.23%。E3 有 142/1200 条正确轨迹受长度罚分。单批单 epoch 分支的旧策略取当前 logp 停止梯度副本，零裁剪比例不能证明同步无误。E1 活跃率与训练真实停止原因无法恢复。
- E3 相对 SFT 的 MATH-500 子集贪心差值 +4.5 个百分点，配对 95% 区间 [−1,10]，p=0.163。AIME 2025 文本版 Base、SFT、E1、E2、E3 分别 2、3、3、3、4 题正确，各 30 题。触顶 131/150，不能推广到更长预算。
- 新建 7 工具仓储环境，含多商品依赖、版本更新、可重试 BUSY、独立计费和库存校验。共 420 个实例，训练/开发/IID/OOD 为 192/36/96/96。开发集 Base 成功 26/36，SFT 成功 16/36，SFT 子目标完成率 86.11% 高于 Base 的 80%。两者共 72 条最终轨迹重放通过。校准时未使用正式 IID/OOD。
- CPU 全量 75 项通过，唯一警告为 pynvml 弃用。V1 Agent 160 条历史轨迹回放分数一致。手写损失存在极端掩码数值风险，V2 增加独立参考实现及差分验证。未更改历史指标。

## 文件与证据

|交付|源码与配置|证据|
|---|---|---|
|[审计](docs/V2_CODE_AUDIT.md) 与 [诊断](docs/V2_TRAINING_DIAGNOSIS.md)|src/v2/objective.py，evaluation/v2_diagnose.py、v2_replay.py，tests/test_v2*.py|outputs/v2/audit01、replay.log、steps.csv、paired.csv、check03 与 docs/figures/v2|
|[多轮任务](docs/V2_AGENT_RESULTS.md)|src/v2 下 warehouse、verify、tasks、rollout、trace、train，configs/v2.yaml，evaluation/v2_agent.py|data/v2/protocol_v2.json，outputs/v2/calibration 下冻结哈希、A1/A2 的 episodes.jsonl 和 summary.csv|
|[数学对照](docs/V2_RLVR_RESULTS.md)|src/v2/budget.py，scripts/build_v2_budget.py，evaluation/v2_budget.py、v2_compare.py、v2_aime.py|outputs/v2 下 E4.yaml、E5.yaml、extension、endpoints.csv、vs_E1.csv、aime 逐条预测和 summary.csv|
|[资源与归档](docs/V2_RESOURCES.md)|scripts/v2_queue.sh、v2_agent.sh、v2_budget.sh|PROJECT_STATUS_V2.md 和阶段退出码|

核验命令见 README 的 V2 专节。AIME 重试成功退出码为 outputs/v2/aime/retry1/exit。check01 曾在推理尚未结束时拒绝不完整轨迹，已增加结束门禁。开发集初次配置受模型默认参数影响，已冻结修正后的贪心协议。脚本层面的测试与预览不能替代真实 1.7B 参数更新。

## 工程交付与复核

- 代码与复现命令见 [README](README.md)、[执行说明](docs/V2_RESOURCES.md)、[第三方仓库说明](docs/THIRD_PARTY.md)。[聚合表](docs/results_v2/README.md) 可随代码查看，完整轨迹和大型权重留在服务器。
- outputs/v2/accepted/check.log 末行 V2 ACCEPT PASS，tests.log 记录 75 passed、1 条 pynvml 弃用告警。冻结哈希、逐题推理设置、采样量、跨预算边界、梯度、配置与合并权重抽查均通过。CPU 验证脚本 evaluation/v2_accept.py 仅需新的空目录输出派生表。
- 主队列服务器时间 17:15:38 至 20:54:22。最终数据盘约余 71 GiB，无 OOM kill。未删除或移动旧模型、数据、备份和实验，未释放服务器。第三方 verl v0.6.0 独立管理，项目 Git 仅保留本地提交。
- 局限包括单训练种子、子集评测、OOD 地板效应、AIME 截断、E1 缺失逐组活跃率及预算越界。固定问题集的置信区间不能反映多次训练随机性。没有未执行的本轮正式实验。
