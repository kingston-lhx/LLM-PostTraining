# 项目进度
2026-12-16 01:25 服务器时间。E1 PID 68320，TaskRunner 69506，outputs/formal/baseline.log 已到 35/100，保存计划 50/100，仅 model。启动前退出码记录机制未知。禁止重启覆盖。
已见 Base、SFT、GRPO-10，SFT 800/80 行，长度诊断 outputs/length_ablation，历史 GSM8K outputs/evaluation。源码未跟踪，原样保留。
待办：E1 验收、E2/E3 全采样统计与串行训练、合并、独立评测、Agent 训练评测、回归、图表及文档。E1 生成量按各步 response_length/mean × 8 恢复，组活跃率待核实。

01:28 E1 运行中。scripts/formal_queue.sh 等待 PID 68320 结束并检查 step100 权重，依次启动 E2、E3。见 outputs/formal/queue.{pid,log,exit}。scripts/build_meter.py 从原 recipe 派生副本，src/rl/sample_cost.py 按 UID 记录过滤前后样本，含溢出。单轮后端 DataProto 未传 finish reason。E2/E3 最大补采批次 32、epoch 上限 6，仍 100 更新步，数据 shuffle 默认 seed 1。按 6 个 FP32 权重约 39 GiB + 三份合并模型 + Agent 与日志预留空间，未保存优化器，不能精确续训。

服务器后台队列：outputs/formal/{queue,after}.{pid,log,exit}。E1 主日志第42步累计 1,601,513 响应 token，最大梯度范数 0.9872。E2/E3 启动前分别验收上游主日志与 Worker、两份 checkpoint 的 ZIP 完整性、梯度有限性。后续自动统计、出图、合并、评测。失败请先看对应日志，勿重启覆盖。
数据源 data/benchmarks/math500.source、data/raw/gsm8k/main。evaluation/freeze.py 对训练题和调试集做 NFKC 去空白字符 9-gram Jaccard ≥0.75 排除，未检出重合，未排除语义改写及预训练污染。冻结哈希见 outputs/formal/freeze.log。各 200 题 greedy，前 32 题另采样 4 次，统一 4096，禁止用结果调参。

01:41 E1 主日志暂留在 49，Worker 69506 已到 51，step50 模型 6.5 GiB。CPU 49 项回归通过，日志 outputs/formal/cpu_tests.log。Agent Hydra 预览 outputs/formal/agent.preview2 通过，第三段 nohup 见 outputs/agent/{pid,queue.log,exit}。多轮用标准 PPO Trainer 保留动作掩码。训练前尚无真实更新结论。

CPU 集成回归已扩展为 50 项通过（outputs/formal/cpu_integration.log），包括真实 verl DataProto、ToolResponse、Inventory 与模拟动作掩码。监测器初次启动转义错误已修正，当前 watch3.pid / watch3.log，轨迹来源 outputs/formal/resources.jsonl。
2026-12-16T01:45:23 baseline Worker 69506 step=55 GPU(MiB,%)=41253, 100 memory=79182430208 bytes
2026-12-16T01:50:24 baseline Worker 69506 step=60 GPU(MiB,%)=44091, 100 memory=79182024704 bytes
2026-12-16T02:00:24 baseline Worker 69506 step=70 GPU(MiB,%)=44073, 100 memory=79079657472 bytes
2026-12-16T02:15:24 baseline Worker 69506 step=83 GPU(MiB,%)=49151, 100 memory=79088836608 bytes
2026-12-16T02:25:24 baseline Worker 69506 step=93 GPU(MiB,%)=44069, 100 memory=79096680448 bytes

02:33 E1 已通过 100 步与 50/100 权重 ZIP 校验，见 baseline.snapshot、baseline.csv。4,058,737 生成 token，训练 acc=0.4975，触顶率 0.255，46 步梯度范数为零，累计 step 6210.86 秒。原 tee 向终端写入阻塞，Worker 已 Final validation，另存积压管道为 baseline.tail.log，未向训练发送信号。
2026-12-16T02:34:07+08:00 baseline checkpoint ready
2026-12-16T02:35:19+08:00 baseline 已通过100步及权重校验，准备 dynamic
2026-12-16T02:35:24 baseline Worker 69506 step=100 GPU(MiB,%)=0, 0 memory=77495873536 bytes
2026-12-16T02:40:24 dynamic Worker 174614 step=2 GPU(MiB,%)=28805, 38 memory=85949702144 bytes
2026-12-16T03:00:25 dynamic Worker 174614 step=11 GPU(MiB,%)=44089, 100 memory=86013956096 bytes
2026-12-16T03:25:25 dynamic Worker 174614 step=22 GPU(MiB,%)=44093, 100 memory=86040276992 bytes
2026-12-16T03:45:25 dynamic Worker 174614 step=31 GPU(MiB,%)=49155, 100 memory=85773324288 bytes
2026-12-16T04:15:26 dynamic Worker 174614 step=42 GPU(MiB,%)=44097, 100 memory=85790531584 bytes
2026-12-16T04:40:26 dynamic Worker 174614 step=51 GPU(MiB,%)=44069, 100 memory=92552548352 bytes
2026-12-16T05:10:27 dynamic Worker 174614 step=61 GPU(MiB,%)=44125, 100 memory=92324147200 bytes
2026-12-16T05:30:27 dynamic Worker 174614 step=71 GPU(MiB,%)=44055, 100 memory=92335411200 bytes
2026-12-16T05:50:27 dynamic Worker 174614 step=80 GPU(MiB,%)=44093, 100 memory=92342456320 bytes
2026-12-16T06:20:28 dynamic Worker 174614 step=90 GPU(MiB,%)=44097, 100 memory=92356202496 bytes
2026-12-16T06:42:57+08:00 dynamic checkpoint ready
2026-12-16T06:44:06+08:00 dynamic 已通过100步及权重校验，准备 combined
2026-12-16T06:50:28 combined Worker 190908 step=2 GPU(MiB,%)=44073, 100 memory=99326672896 bytes
2026-12-16T07:10:28 combined Worker 190908 step=11 GPU(MiB,%)=50155, 100 memory=99388936192 bytes
2026-12-16T07:35:29 combined Worker 190908 step=21 GPU(MiB,%)=44105, 100 memory=99418914816 bytes
2026-12-16T08:05:29 combined Worker 190908 step=31 GPU(MiB,%)=25891, 39 memory=99433312256 bytes
2026-12-16T08:30:30 combined Worker 190908 step=40 GPU(MiB,%)=44055, 100 memory=99448889344 bytes
2026-12-16T08:55:30 combined Worker 190908 step=50 GPU(MiB,%)=44069, 100 memory=106563297280 bytes
2026-12-16T09:25:30 combined Worker 190908 step=61 GPU(MiB,%)=44099, 100 memory=106240233472 bytes
2026-12-16T09:45:31 combined Worker 190908 step=71 GPU(MiB,%)=44057, 100 memory=106221748224 bytes
2026-12-16T10:05:31 combined Worker 190908 step=80 GPU(MiB,%)=44059, 100 memory=106182094848 bytes
2026-12-16T10:35:31 combined Worker 190908 step=91 GPU(MiB,%)=44097, 100 memory=106192625664 bytes
2026-12-16T10:56:26+08:00 combined checkpoint ready
2026-12-16T10:56:47+08:00 plots 三组训练通过验收
2026-12-16T10:57:47+08:00 benchmark 开始合并与独立评测
2026-12-16T11:00:32 combined Worker 190908 step=100 GPU(MiB,%)=53913, 100 memory=119301025792 bytes
2026-12-16T11:39:48+08:00 benchmark 评测通过
2026-12-16T11:39:48+08:00 benchmark exit=0，详见 outputs/formal/after.log、queue.log 和各阶段独立日志
2026-12-16T11:40:55+08:00 Agent smoke 开始 3 步
2026-12-16T11:42:56+08:00 Agent smoke 梯度、轨迹及参数差异通过
2026-12-16T11:43:41+08:00 Agent formal 开始 20 步
2026-12-16T11:47:53+08:00 Agent formal 梯度、轨迹及参数差异通过
2026-12-16T11:50:56+08:00 Agent rl exit=1，详见 outputs/agent/queue.log 和阶段日志

11:51 数学五模型评测验收通过。Agent 初版 3+20 步参数确有变化，但 skip_tokenizer_init 清空消息中的 tool_calls，训练奖励漏记查询。保留初版 outputs/agent 与模型，正式以 outputs/agent_v2 为准。采用原始动作 token 重放，观察位跳过。初版汇总因评测脚本切换输出路径失败，旧数据不用于正式报告。已启动 scripts/launch_v2.sh 做回归、3+20 步和统一评测。
2026-12-16T11:51:31+08:00 Agent v2smoke 开始 3 步
2026-12-16T11:53:29+08:00 Agent v2smoke exit=1，详见 outputs/agent_v2/queue.log 和阶段日志

11:59 v2smoke 24 条轨迹完成，检查程序仍读取旧目录，修正 evaluation/check_agent_v2.py 后由 scripts/resume_v2.sh 直接验收已有权重并续接，无重复训练。日志 outputs/agent_v2/resume.log。数学配对分析见 outputs/benchmark/paired.csv。
2026-12-16T11:59:06+08:00 Agent v2formal 开始 20 步
2026-12-16T12:03:20+08:00 Agent v2formal 梯度、轨迹及参数差异通过
2026-12-16T12:06:33+08:00 Agent rl exit=0，详见 outputs/agent_v2/resume.log 和阶段日志

## 最终验收 · 2026-12-16 12:08 后

E1/E2/E3 全部 100 步，数学模型均已合并，3280 条预测已核验。Agent 正式使用 v2，3 步验证与 20 步训练均通过，独立评测 3×64，resume.exit=0。CPU 51 项通过，evaluation.verify_delivery 输出 PASS。完整结果见 FINAL_REPORT.md、docs/RLVR_RESULTS.md、docs/AGENT_RESULTS.md。GPU 空闲，磁盘余约 5.8 GiB，未删除任何既有成果。旧队列和旧 PID 仅供追溯，不要重复运行。后续只读检查使用 python -m evaluation.verify_delivery。
