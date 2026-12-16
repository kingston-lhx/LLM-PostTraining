# 项目面试手册

以下观测来自 outputs/length_ablation、outputs/evaluation/gsm8k_summary.csv、outputs/formal 和 outputs/formal/cpu_tests.log。尚无对照的机制只讨论实现边界。

|问题|原理与关键机制|实现位置|可核实的项目现象|
|---|---|---|---|
|SFT 与 RL 优化什么？|示范 token 交叉熵与期望轨迹奖励，目标不同|src/sft/train.py、src/rl/manual_grpo.py|历史 GSM8K 严格评分 SFT 88%，10 步后 85.5%，奖励训练不保证泛化|
|PPO 和 GRPO 如何估计基线？|PPO 常用价值网络与 GAE，GRPO 用同题采样统计替代 critic|scripts/train_verl_dynamic.sh|每题 4 条，无独立价值网络训练|
|优势如何估计？|A=(R−μ)/(σ+ε)，同分组没有相对信号|src/rl/advantage.py|4096 诊断只有 1/12 组有信号，8192 为 5/12|
|重要性采样为何需要旧策略？|r=exp(logπ新−logπ旧)，纠正采样与更新策略差异，长序列连乘方差高|src/rl/grpo_loss.py|E1 第 35 步近似 KL 与裁剪比例均为 0，每批一次更新限制了可见偏移|
|裁剪是否限制所有梯度？|取 min(rA,clip(r)A)，仅在继续朝有利方向超界时截断|src/rl/grpo_loss.py|E1 clip=0.2，未做不同阈值消融|
|参考 KL 与 PPO KL 相同吗？|参考模型约束长期漂移，旧策略近似 KL 描述单次变化。令 x=logπref−logπ，可用 exp(x)−x−1|src/rl/grpo_loss.py|正式配置关闭参考 KL，不能归因于 KL 正则|
|如何减少奖励投机？|限定思考结束与最终答案位置，另查正确性和长度|src/rewards/dapo_reward.py|8192 诊断 V1/V2 有 6.25% 判定分歧|
|RLVR 是否等同精确字符串匹配？|解析 LaTeX 后验证等价性，格式失败仍可能误伤|src/rewards/math_verify_reward_v2.py|历史 10 步模型严格 85.5%，数字评分 86.5%|
|动态采样的代价？|只保留 std(acc)>0 的组，拒绝与溢出也消耗解码|src/rl/sample_cost.py、evaluation/formal.py|测试中 4 组有 3 组活跃，更新只用 2 组，48 token 中丢弃 24|
|与完整 DAPO 的差别？|仅借用动态采样与软长度惩罚，保留对称裁剪及序列均值|scripts/train_verl_overlong.sh|8192 上限下末 2048 token 线性扣分，最大 0.5，不能按该分数报正确率|
|FSDP2 有什么作用？|分片参数、梯度与优化器状态，多卡按需聚合|scripts/train_verl_dynamic.sh|单卡只观察到 world_size=1 的约 6.5 GiB 权重文件|
|CPU Offload 有何取舍？|节约显存但引入主机内存及 PCIe 流量|scripts/train_verl_a100.sh|关闭后 E1 第 35 步保留显存约 46.33 GiB，缺少同机对照|
|SGLang 如何加速 rollout？|连续批处理调度并发请求，训练后同步权重|scripts/train_verl_a100.sh|配置并发 8，长尾阶段日志出现只剩 1 条请求|
|KV cache 为什么占显存？|约 2×层数×KV 头数×头维×缓存 token×每元素字节数|evaluation/profile_length_ablation.py|总生成量由 144102 增至 203815，累计生成量不等于瞬时缓存|
|如何定位 GPU 瓶颈？|拆解生成、重算、更新耗时并看 MFU，利用率高不代表算力饱和|evaluation/formal.py|E1 第 35 步生成约 41.78 秒，更新约 16.94 秒，全步 63.12 秒|
|多轮强化学习如何建模？|每次生成是动作，工具返回改变状态，终局奖励驱动整条轨迹|scripts/agent_train.sh|Hydra 已解析 5 轮上限，实际训练以 validated.json 为准|
|工具调用如何防止越权？|结构校验、白名单 AST、运算范围限制|src/agent/env.py|测试拒绝函数调用、幂运算、除零、超长输入|
|为什么需要动作掩码？|损失分母仅累计动作位，观察参与注意力。直接重建响应掩码会混入工具结果|src/agent/manager.py、verl/workers/rollout/schemas.py|源码中工具注入 loss_mask=False，正式轨迹逐 token 保存供复核|
|环境怎样终止？|reset 初始化隐藏库存，step 检查 deadline、轮数及 final|tests/test_inventory.py|超时与重复调用用例通过，未完成任务无成功分|
|如何处理信用分配？|同轨迹动作共享组内优势，过程奖励缩短反馈路径，也可能诱发刷分|src/agent/env.py|正确查询与答案得 1，重复无结果轨迹测试为负，不能将单测当成功率|

## 用结果回答追问

- 动态筛选值得吗？E1 有 46 步零梯度，E2、E3 均为零次。E2 代价约为 E1 的 3.20 倍生成量，MATH-500 子集贪心 68.5%，低于 E1 的 70%。消除同分组与提升泛化是两个问题。
- 如何排查奖励链路？初版工具执行成功，奖励却漏记查询。对齐 messages、工具响应和动作掩码后，定位到 SGLang 清空 tool_calls 的分支。src/agent/env.py 现在按原始 token 重放。160 条正式轨迹中 158 条包含非动作上下文。
- 如何证明发生更新？evaluation/check_agent_v2.py 核对梯度和原始权重，evaluation/verify_delivery.py 复查合并模型。20 步后第 14 层查询投影最大绝对变化约 1.69e−5。独立库存任务 SFT、RL 均 64/64，参数变化不等价于收益。
- 如何解释长度惩罚？E3 的训练二值正确率 48.875%，塑形后均值 0.29845。独立 MATH-500 触顶率从 SFT 的 28.5% 降到 22%，但 32 题采样子集 pass@1 下降。应结合分歧样本与预算讨论，见 RLVR_RESULTS.md。

## V2 专项追问

|问题|机制、实现与实证|
|---|---|
|为什么 ratio 恒等于 1 仍有梯度？|在 verl 的 dp_actor.py 单批分支，分母为 stopgrad(logπ)，前向比值为 1，但对分子 logπ 的偏导仍为 1。tests/test_v2_math.py 验证 A=1 时负目标斜率为 −1。300 步实际裁剪率为 0。|
|标准差约定影响什么？|手写用总体标准差，verl 用样本标准差。两条奖励 [1,0] 给出约 ±1 与 ±0.707，四条同一非恒定组的标准化幅值相差约 13.4%。见 src/v2/objective.py。|
|为什么有效样本占比上升，单位成本收益却可能下降？|E2/E3 入选响应量仅为全部的 35.86% 和 35.23%。src/v2/budget.py 在筛选前计费，凑齐合法更新组才停止。历史首次越界 35/31 步不等于新实验结果。|
|如何检测工具观察被误监督？|src/v2/trace.py 逐段复建提示、动作与环境观察并断言 token 及 mask。旧记录中出现过模型自己生成的伪响应标签，不能靠正则断定泄漏。最终开发集 72 条轨迹重放通过。|
|过程分为什么可能误导？|双商品任务 SFT 开发集 12 题均完成子目标，但均未成功提交。src/v2/verify.py 独立重算费用和库存，重复请求不再增加进度。达到局部目标不能替代终局验证。|
|如何回答提升是否显著？|使用同题配对差值与精确二项检验。E3 相对 SFT 的 MATH 子集差值 4.5 个百分点，95% 配对 bootstrap 区间 −1 至 10 个百分点。AIME 仅一题分歧，不能宣称稳定提升。|
