# 字段和来源

这些表来自服务器 outputs/v2/accepted 和 outputs/v2，保留原始浮点精度，无题面、逐条响应或模型参数。

- cost.csv 记录全部采样响应量、入选和拒绝量、非零梯度步、计时与显存。prior 为最后一步之前的累计量。excess、percent 对所有行按 E1 基准计算；只有 E4/E5 使用该停止目标。
- math.csv 按模型、集合和解码模式汇总。accuracy 仅指 greedy；采样模式只填 pass@k。seconds 合计生成耗时，不含评分与引擎初始化。
- pairs.csv 与 agent_pairs.csv 的 delta 为 arm 减 reference 或 ref，比例以 1 为满分，low/high 为 95% 配对 bootstrap 区间。p 为精确双侧检验。
- agent_training.csv 为两组 3 步与 20 步的训练汇总。
- agent_results.csv 的 all 为全分区汇总。transfer 与对应 OOD 全集相同，不能重复计数。recovery 缺失表示 opportunities 为 0。hacking 为过程奖励投机代理比例。
- agent_failure.csv 是每组按终止与失败类型划分的互斥计数，含成功列。逐条证据保留在服务器。
