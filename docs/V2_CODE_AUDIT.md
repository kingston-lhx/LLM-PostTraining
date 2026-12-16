# V2.1 源码审计

审计基线为 V1 的三个 100 步模型和 Inventory 修正版。原始输出只读。检查依据包括本地 third_party/dapo_import/recipe/dapo、环境 site-packages/verl、src/rl、src/agent、原始 worker 与采样事件。测试见 tests/test_v2_math.py，输出 outputs/v2/audit01。以下各项区分静态路径、独立数值验证和历史数据可证范围。

## 目标与梯度

1. src/rl/manual_grpo.py 的 response_log_probs 用 ids[:-1] 最后 n 个 logits 对齐 n 个回答标签，单条无 padding，逐条除以组大小再 backward。ref 是更新前策略快照，仅能解释本次手写验证，不能视为跨步冻结的 SFT 参照。
2. src/rl/advantage.py 按总体标准差归一化。verl/trainer/ppo/core_algos.py 的 compute_grpo_outcome_advantage 按 UID 聚合，使用样本标准差。手算 [1,0] 分别约为 ±1 与 ±0.7071，四样本对应缩放约 0.866。同分组均为零。verl 对单条组保留原分，正式组大小固定为 4。V2 参考实现拒绝 singleton。组内奖励先按整条序列求和再乘响应 mask，所以观察位上的误写奖励仍会污染整组，不能指望末端 mask 抵消。V2 在求和前检查奖励支撑集。
3. ratio=exp(logπ−stopgrad(logπ_old))。正优势 r=1.5 时负目标为 −1.2、梯度 0，负优势 r=0.5 时为 0.8、梯度 0。反方向仍有梯度。r=1 且 A=1 时梯度为 −1。手写 clip_fraction 统计越界，verl pg_clipfrac 统计实际被裁剪，后者还对负优势使用 dual clip。两种统计不可直接合并。
4. dp_actor.py 的单 mini batch、单 epoch 分支将旧 logp 设为当前 logp.detach()。因此正式数学训练 ratio 在该前向等于 1，clipfrac 为零。策略梯度经分子传播；该口径不能诊断 rollout 与训练权重偏移。rollout IS 和参考 KL 在正式配置中关闭。手写 KL 取 d=logπref−logπ，exp(d)−1−d 在 d=ln2 时为 1−ln2，导数 −1。仅在相应采样分布下才能解释为 KL 的蒙特卡洛估计。
5. 手写 grpo_loss.py 先 exp 再乘 mask。构造 padding log ratio=1000 可触发 inf×0，空行长度 clamp 为 1 还会稀释均值。此问题影响手写接口对异常输入的鲁棒性。V1 正式训练走 verl（log ratio 截断至 ±20），没有证据表明该边界改变已有分数。新增 src/v2/objective.py 先屏蔽、校验有效行，断开旧策略和参考梯度，按序列均值聚合，通过双精度差分检查。未修改历史代码。

## 采样、奖励和同步

- dapo_ray_trainer.py 在过滤前重复题目并分配 UID。检查每个 UID 恰好 4 条且只属于一步，入选两组均要求二值分数有差异。按采样事件而非文本去重，跨 epoch 重访也消耗推理资源。UUID 不等于题目 ID，历史文件无法精确估计每道题被重复抽取的次数。
- src/rewards/dapo_reward.py 要求思考结束并验证最终 boxed，verl/workers/reward_manager/dapo.py 把 acc 与塑形值分开，在最后有效回答 token 写入 R。惩罚为 max(0,L−6144)/4096。L=6144、7168、8192 时为 0、0.25、0.5。逐条重算 E2/E3 的二值与塑形关系，按步对账生成量、使用量、活跃率及平均奖励。数学训练没有保留完整解码文本，无法据此复判所有正确标签。
- verl/workers/sharding_manager/fsdp_sglang.py 的 wake_up 经 update_weights 和分桶 sgl_update_weights 同步，再运行采样。现有证据包括实际执行日志、非零梯度与合并权重差异。历史缺少逐次传输哈希或同前缀双端 logits，不能证明每次同步都一致。新协议要求保留策略版本与生成配置。
- 多轮应走标准 trainer 保留 response_mask。DAPO 的 compute_response_mask 重建会把中间观察当回答。SGLang schemas.py 在 assistant 追加时标记动作，在工具观察与下一轮模板处填零。V1 manager 在最后有效动作位放置总奖励，再由 GRPO 广播。整条轨迹共享同一优势，不能把过程分理解成逐动作因果归因。已有 episodes 先去 padding，无法反查原始 padding 位；另有模拟 DataProto 集成测试。
- V1 环境 final 可在无查询时得到部分正确分，任务成功另需查询。超时只在调用边界检查，重放会重新启动计时；旧解析器容许部分额外文本。V2 使用严格 JSON、终局状态与独立验证器，区分工具错误、重复动作和恢复，避免将历史任务的满分外推到长程任务。

### 重放结果与影响范围

outputs/v2/replay.log 记录 160 条训练轨迹、492 个动作段。重放奖励及成功标记差异均为 0，14 条未提交，未发现无查询的成功轨迹。417 个调用起始标签仅对应 347 条真实工具消息。11 个动作段有多个调用标签，相关轨迹无成功。第 19 行 P1103 在 1024 个动作 token 内自行生成了 tool_response 标签，context=0、奖励 −0.1。该标签来自模型文本，不能按字符串断言观察泄漏。历史非法率计的是解析后的尝试，不等于每个原始标签的失败率。未保留完整引擎内部事件，无法逐个恢复被丢弃的调用。V2 将验证工具执行与状态结果。

V1 规范化后筛选训练集无精确重复，训练与验证、SFT 与 RL、冻结数学题与两类训练题的交集均为 0。Base 与 SFT chat_template 一致。仍不能排除等价改写、预训练污染或验证器误判。

### 新实现验证边界

tests/test_v2_model.py 在随机初始化的微型 Qwen3 上比较稀疏与全长 logits，确认位置 t−1 对应动作 t，梯度仅到适配器。tests/test_v2_update.py 在 CPU 合成概率表上验证工具和提示位无直接监督梯度。它们仍作为上下文参与注意力。这不构成真实 1.7B 训练验证。tests/test_v2_budget.py 回放首次预算边界。完整测试 75 项见 outputs/v2/check03/pytest.log。

## 正式验收补充

实际 GPU 训练已在上述 CPU 测试之后独立完成。evaluation/v2_agent_results.py 重放两次 3 步和两次 20 步共 368 条训练轨迹，核对 768 条测试轨迹、策略步、组内优势、环境与动作掩码。四份适配器均记录有限梯度与正的最大参数变化。CPU 的 evaluation/v2_merge_agent.py 对两个正式适配器执行安全合并，核对 56 个 q/v 权重张量与固定输入末位 logits。无逐次参数同步哈希的 V1 限制仍保留。

evaluation/v2_accept.py 复核 E4/E5 配置、成本、首个越界条件、模型与逐题参数。合并后的第 14 层 q_proj 相对 SFT 分别有 240496 与 261237 个元素改变。冻结协议和数据 SHA-256 校验通过。证据为 outputs/v2/accepted/check.log、tests.log、exit，75 项测试通过。未将非零梯度或权重变化解释为能力增益。
