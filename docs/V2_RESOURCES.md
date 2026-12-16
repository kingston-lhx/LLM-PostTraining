# V2 资源与执行边界

12 月 16 日初检项目卷 147 GiB、余 5.8 GiB，后续 df 显示 246 GiB、余 105 GiB。未执行扩容、挂载、删除或移动。A100 SXM4 80 GB，nproc 返回 2，cgroup CPU 配额上限相当于 12 核。内存上限 120 GiB，初始用量约 109 GiB，绝大部分是文件缓存。主机 free 不能替代 cgroup。以下是训练前估算，授权后的实测见末节。

|事前估算|预计显存|新增磁盘峰值预留|响应 token|预计时间|
|---|---|---|---|---|
|A3、A4 各自 3 步|12–40 GiB|每组 0.2 GiB|各约 5800，上限 36864|每组 2–6 分钟|
|A3、A4 各自 20 步|12–40 GiB|每组 0.5 GiB|各约 38500，上限 245760|每组 10–30 分钟|
|四策略 IID+OOD 推理|7–16 GiB|0.5 GiB|768 条，约 18 万，上限 1179648|合计 25–60 分钟|
|E4|46–60 GiB|约 10.3 GiB，建议 14 GiB|目标 4058737，首次合法越界停止|80–110 分钟加合并评测 10–15 分钟|
|E5|46–60 GiB|约 10.3 GiB，建议 14 GiB|同 E4|80–110 分钟加合并评测 10–15 分钟|

串行运行，全部保留建议至少 32 GiB 空间。E4/E5 各保留约 6.5 GiB FP32 单卡权重与约 3.8 GiB 合并目录。V1 峰值保留显存 46.33 GiB，历史越界计时约 79–81 分钟。生成预算不保证时长，单步最多 32×8×8192 个响应 token。

A3/A4 采用独立 LoRA，按 28 层、hidden 2048、q 输出 2048、v 输出 1024、rank 8 计算每个适配器 1605632 个参数，FP32 约 6.1 MiB。预留空间含轨迹、日志。开发实测两模型共 139 秒、峰值保留显存 7.37 GiB，SFT 平均 240.64 动作 token，每步 8 条折算；V1 Agent 20 步含启动保存约 254 秒、保留显存约 34.54 GiB。新实现按轨迹反向传播，吞吐与显存待 smoke 实测。

## 保留与归档

保留 Base、合并 SFT、V1 E1/E2/E3 与 Agent 最终模型、全部有效 checkpoint、数据、备份、源码、配置、事件、预测和哈希。V2 保留每个 smoke 和正式适配器及最终 E4/E5 权重。归档候选包括 Inventory 初版 smoke/formal 两份约 13 GiB、修正版 smoke 约 6.5 GiB、早期 GRPO-10 与中间步副本。未执行归档。迁移前需另行确认目的地、哈希和恢复方式。

## 独立副本复现入口

只在明确授权、GPU 空闲且资源复核通过后执行。脚本默认禁用训练，必须使用空白输出目录。实际执行前设置 V2_TRAIN_AUTHORIZED=yes。独立队列从项目根目录运行 nohup bash scripts/v2_queue.sh >outputs/v2/authorized_queue.log 2>&1 </dev/null &。A3/A4 先验证再正式训练。E4/E5 仅保存最终模型，无法精确恢复优化器。失败时检查分阶段日志及退出码，不可直接重跑覆盖。

## 实测资源与保留情况

串行 GPU 队列于 2026-12-16 17:15:38 启动，20:54:22 完成。A3/A4 正式训练峰值保留显存约 8.30/8.36 GiB，步计时分别 324/313 秒。E4/E5 峰值保留显存均约 46.33 GiB，步计时约 81/83 分钟。A3/A4 除适配器外各额外保留一份 FP32 合并导出，原估算只计适配器。项目盘使用量从约 141 GiB 增至 175 GiB，余约 71 GiB，使用量差值约 34 GiB，不能据此断言瞬时峰值。后续同规模复现建议预留至少 45 GiB。无 OOM kill，服务器未释放。原先归档候选均未处理。

### 复核入口和落盘顺序

本次正式输出在 outputs/v2 下，authorized/exit、agent_queue/exit、exports/exit、agent_recheck/exit、E4/exit、E5/exit、accepted/exit 均为 0。不要在已完成目录重新训练。重跑只读校验可新建空的核验目录并传给 python -m evaluation.v2_accept。训练队列与 CPU 辅助脚本解耦，避免辅助检查失败触发重训。全新副本应先准备 README 中的 V1 依赖与冻结数据，并完成预检查。在项目根目录按以下次序操作，各输出目录需为空或不存在。

~~~bash
# 仅供获授权的全新训练副本。前置协议与校验记录必须可用。
export PATH=/root/gpufree-data/envs/verl-rl/bin:$PATH
export PYTHONPATH=$PWD HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0
# 显式授权变量由外部设置
nohup bash scripts/v2_queue.sh >outputs/v2/authorized_queue.log 2>&1 </dev/null &
# 以下两项可在队列启动后同时等待，不占用 GPU
nohup bash scripts/v2_export.sh >outputs/v2/export.log 2>&1 </dev/null &
nohup bash scripts/v2_post_agent.sh >outputs/v2/agent_check.log 2>&1 </dev/null &
# 等两个辅助脚本与主队列均成功后，使用未占用的验收目录名
bash scripts/v2_final_check.sh accepted
~~~

本次训练结束后的验收脚本还支持 AIME 首次成功或带 retry1 的冻结记录。所有实际训练和评分均使用原冻结协议。
