# V2 阶段交付报告

2026-12-16。当前授权范围内的 V2.1 审计、V2.2 环境与校准、预算停止器准备和现有模型补充评测已完成。正式训练尚未启动。V1 模型、检查点和原始记录保留，未安装或升级依赖，未提交或推送。

## 可复核结论

- 重新对账 V1 三组共 300 步。E1/E2/E3 响应量仍为 4058737、12970787、13064851。E2/E3 采样后真正进入更新的 token 占 35.86% 和 35.23%。E3 有 142/1200 条正确轨迹受长度罚分。单批单 epoch 分支的旧策略取当前 logp 停止梯度副本，零裁剪比例不能证明同步无误。E1 活跃率与训练真实停止原因无法恢复。
- E3 相对 SFT 的 MATH-500 子集贪心差值 +4.5 个百分点，配对 95% 区间 [−1,10]，p=0.163。AIME 2025 文本版 Base、SFT、E1、E2、E3 分别 2、3、3、3、4 题正确，各 30 题。触顶 131/150，不能推广到更长预算。
- 新建 7 工具仓储环境，含多商品依赖、版本更新、可重试 BUSY、独立计费和库存校验。共 420 个实例，训练/开发/IID/OOD 为 192/36/96/96。开发集 Base 成功 26/36，SFT 成功 16/36，SFT 子目标完成率 86.11% 高于 Base 的 80%。两者共 72 条最终轨迹重放通过。无正式 IID/OOD 推理或调参。
- CPU 全量 75 项通过，唯一警告为 pynvml 弃用。V1 Agent 160 条历史轨迹回放分数一致。手写损失存在极端掩码数值风险，V2 增加独立参考实现及差分验证。未更改历史指标。

## 文件与证据

|交付|源码与配置|证据|
|---|---|---|
|[审计](docs/V2_CODE_AUDIT.md) 与 [诊断](docs/V2_TRAINING_DIAGNOSIS.md)|src/v2/objective.py，evaluation/v2_diagnose.py、v2_replay.py，tests/test_v2*.py|outputs/v2/audit01、replay.log、steps.csv、paired.csv、check03 与 docs/figures/v2|
|[多轮任务](docs/V2_AGENT_RESULTS.md)|src/v2 下 warehouse、verify、tasks、rollout、trace、train，configs/v2.yaml，evaluation/v2_agent.py|data/v2/protocol_v2.json，outputs/v2/calibration 下冻结哈希、A1/A2 的 episodes.jsonl 和 summary.csv|
|[数学对照](docs/V2_RLVR_RESULTS.md)|src/v2/budget.py，scripts/build_v2_budget.py，evaluation/v2_budget.py、v2_compare.py、v2_aime.py|outputs/v2 下 E4.yaml、E5.yaml、extension、endpoints.csv、vs_E1.csv、aime 逐条预测和 summary.csv|
|[资源与归档](docs/V2_RESOURCES.md)|scripts/v2_queue.sh、v2_agent.sh、v2_budget.sh|PROJECT_STATUS_V2.md 和阶段退出码|

核验命令见 README 的 V2 专节。AIME 重试成功退出码为 outputs/v2/aime/retry1/exit。check01 曾在推理尚未结束时拒绝不完整轨迹，已增加结束门禁。开发集初次配置受模型默认参数影响，已冻结修正后的贪心协议。脚本层面的测试与预览不能替代真实 1.7B 参数更新。

## 尚未验收

A3/A4 的 3 步真实 smoke、20 步正式训练、四策略 IID/OOD 测试及 E4/E5 的预算训练、合并和评测待授权。当前剩余空间约 105 GiB，预计新增峰值建议预留 32 GiB。没有后台训练等待自动触发。预算脚本使用实际跨越后的合法边界；历史第 35/31 步只用于测试。新适配器选择与训练时间仍需 GPU 验证。单种子、子集评测、题目污染无法完全排除和新任务固定模板均限制泛化推断。
