# V2 数学预算对照与泛化

## 已观测的端点

以下仅为 V1 的三组各 100 步结果，贪心评测各为冻结 200 题。区间为相对 E1 的同题差值 95% 配对 bootstrap，10000 次，固定 seed 2026。p 为双侧精确 McNemar，未校正多重比较。

|策略|全部生成量|累计步计时|GSM8K|MATH-500|MATH 差值区间，百分点|p|
|---|---:|---:|---:|---:|---|---:|
|E1|4,058,737|6211 秒|88.5%|70%|参照|—|
|E2|12,970,787|14739 秒|88.5%|68.5%|[−6.5,3.5]|0.701|
|E3|13,064,851|15022 秒|89%|71.5%|[−4,7.5]|0.728|
|E4|待授权|—|—|—|—|—|
|E5|待授权|—|—|—|—|—|

![准确率与成本](figures/v2/endpoints.png)

数据见 outputs/v2/endpoints.csv、vs_E1.csv。图上只展示已经评测的模型。E3 比 E1 多生成约 900 万 token，在 MATH 子集上多答对 3 题，证据不足以证明收益抵消解码成本。训练步计时不含完整初始化、合并和评测。即使响应 token 接近，prefill、上下文长度分布、同步和更新次数仍会影响 GPU 时间及 FLOPs。

## 等生成预算预注册

两组从原始合并 SFT 开始，继承 E2/E3 的数据、shuffle seed 1、采样配置、单卡 FSDP2 与 SGLang。训练目标 4,058,737 响应 token，保留 100 步安全上限和 constant 1e−6 学习率，无预热。E4 用 acc 动态采样，E5 叠加长度塑形。Hydra 预览 outputs/v2/E4.yaml 和 E5.yaml 与历史 actor_rollout_ref、algorithm、reward_model 配置块逐项一致。

scripts/build_v2_budget.py 从原始本地 Trainer 构造独立副本，差异见 outputs/v2/extension/recipe/dapo/changes.diff。src/v2/budget.py 在过滤前累加 attention_mask 响应后缀的有效长度，包括拒绝和溢出。E1 只能由同一步响应均值乘 8 还原，缺少逐条真实引擎 finish reason。口径是后端交付的有效响应 token，不包含提示词或内部被丢弃的候选。

首次达到目标后若还缺有效组，继续补采，凑齐两组后完整更新并保存。首次跨越边界不回退、不预设步数、不以测试结果选点。可能超出预算，报告实际差值、前一合法边界、累计时长和更新数。到达 100 步仍未满足或采样预算失败时拒绝验收。evaluation/v2_budget.py 检查所有 UID、步级成本、学习率、梯度、权重 ZIP 与预算停止条件，再合并并用 V1 冻结题单评测。

历史事件离线回放仅用于验证停止器。E2 在第 35 步首次越界，4,177,721 token，超 118,984；E3 第 31 步，4,217,717 token，超 158,980。对应累计步计时约 4863 和 4756 秒。它们不是 E4/E5 结果，历史没有这些步的权重。真实结果由脚本在运行后重新计量。

## AIME 2025 补充评测

采用 ModelScope 的 [OpenCompass AIME2025](https://www.modelscope.cn/datasets/opencompass/AIME2025) 两卷各 15 题。保留源文件、树元数据、下载地址及 SHA-256（data/v2/aime）。卷二第 5 题把角度后缀剥离并保留 raw_answer，30 个整数与 [math-ai/aime25](https://www.modelscope.cn/datasets/math-ai/aime25) 逐项相同。后者有 5 题包含 Asymptote 源文本，输入统一采用 OpenCompass 文本，未注入图像。题面表达差异可能影响结果。按规范化 9-gram Jaccard ≥0.75 与 SFT、RL 训练和调试题比对，最高 0.2056，未检出重合。未排除语义改写和预训练污染。

冻结后一次性统一评测。使用 Base 模板，thinking，SGLang 贪心，最大 4096，严格思考结束与 boxed 判分。没有用 AIME 调参。输出见 outputs/v2/aime 下逐模型 JSONL 及 summary.csv，实际运行退出码在 retry1/exit。初次冻结因源答案带单位被拒，未消耗模型推理。

|模型|正确|触顶|生成 token|
|---|---:|---:|---:|
|Base|2/30|28|121801|
|SFT|3/30|26|115160|
|E1|3/30|27|119584|
|E2|3/30|26|118526|
|E3|4/30|24|116214|

共 591285 token，131/150 触顶。E3 对 SFT 配对仅多对 1 题，双侧精确检验 p=1。只有一个分歧样本时经验 bootstrap 区间极易退化，不能据此宣称能力提升。结论仅针对本题面和长度限制。
