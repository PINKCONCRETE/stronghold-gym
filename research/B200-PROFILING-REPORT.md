# 精确 PPO 的 CPU、GPU 与环境等待

原版 Small 的主要成本取决于受控席位。单席的长尾来自等待三个 Bot 完整结算；四席的首要问题是每步同步屏障、worker 冷启动以及很小的推理 batch。消除这些成本之后，PPO 更新占比明显增加。单看 nvidia-smi 的利用率无法分辨这三种情况。[汇总 CSV](b200/summary/rollout-profile.csv)

## 同一更新中的时间线

独立诊断在 B20Z 上记录 Python perf_counter、环境线程上的 reset/step/rpc 和 CUDA events。下表取第二个更新。各层存在嵌套，并发线程按墙钟区间求并集，行内各列有重叠。CUDA 列是 stream 上的 forward 区间，包含 kernel 间排队空隙。Node 的 RPC 列从 Python 调用开始计到收到结果，包含引擎执行和数据往返。

| 原版配置 | rollout | reset 并集 | step 并集 | Python 解包/上传调用 | GPU forward 跨度 | 未满 batch 的推理次数占比 |
|---|---:|---:|---:|---:|---:|---:|
| 4 局，1 席 | 35.721 s | 0.830 s | 33.870 s | 0.029 s | 0.643 s | 66.7% |
| 4 局，4 席 | 4.894 s | 0.886 s | 2.817 s | 0.035 s | 0.846 s | 25.5% |
| 8 局，4 席 | 6.865 s | 0.885 s | 4.496 s | 0.052 s | 1.095 s | 44.1% |

![八局四席，CPU 环境请求和 GPU forward 时间线](b200/summary/timeline-waits-s4.svg)

8 局各自用了 113、124、170、132、133、116、105、95 个受控动作。主线程在 Future.result 内共花 5.379 秒，约占 rollout 的 78.4%，包括并行 reset 的等待。170 次推理触发 340 次 CUDA tensor 的 CPU 读回，这些调用实测共占 0.010 秒。每次解包会为浮点、ID、掩码三组数据发起异步上传，记录的是 Python 调用时间。forward 内部也可能同步，0.010 秒只覆盖显式 .cpu()。GPU forward 跨度只覆盖 rollout 的 16.0%；其余时间包含环境推进、启动、主线程调度、传输和关闭。时间线直接呈现个别环境晚返回时其他环境和 GPU 的空档。[Chrome/Perfetto 原始时间线](b200/raw/profile/waits-s4.json.gz)

四局单席的受控动作数为 77、72、108、36。落到 R14 的三个 step 中位延迟 4.98 秒，P95 为 6.78 秒，最长终局 step 为 6.98 秒。三个样本不足以估计稳定的后期尾延迟。按结果回合归类时，一个 step 可以跨多个回合，还可能包含学习席淘汰后 Bot 的最后几轮。四席同批四局为 108、145、124、140 动作，结束于 R5 左右。两类局面的 Boss 计算量和策略分布差别很大。[各回合样本数及延迟](b200/summary/round-latency.csv) · [单席时间线](b200/summary/timeline-s1.svg)

## 引擎工作和 IPC

两次 4 局 profile 的原始 V8 CPU 采样覆盖 16 个 worker，每个约 2 ms 取样。合计采样时长含空闲，idle 占 71.73%。AI 文件含索敌和移动等工作，占全部样本 3.88%；battle/status.js 占 1.07%，blocking.js 占 0.62%。函数 _tickBuffs 占 0.85%，模块解析 compileSourceTextModule 占 0.68%，GC 占 0.64%。按名字匹配 path 的样本为 0.11%，仅反映命名命中的栈顶。tactical_encoding.mjs 占 0.25%；名字含 mask 的样本占 0.014%。这些是栈顶独占时间，不能据此拆出所有技能、Buff、寻路或掩码计算的总调用树成本。[函数和模块明细](b200/summary/node-cpu.csv) · [V8 CPU profiles](b200/raw/profile/js)

一次战术观测为 20,303 字节。8 局四席每次 step 返回二进制观测，另有 JSON 头。请求是三段动作，Python 发出后等待 Node。对上述 4 局单席，33.870 秒的 step 并集远大于 0.643 秒的 forward；R14 单次请求可持续数秒。将整个 RPC 时长归入管道传输会大幅高估 IPC。当前 CPU 样本不能独立辨认内核管道复制、Python GIL 争用或 NUMA 远端访问所占比例。CPU 亲和、worker 峰值 RSS、CUDA 设备与 cgroup 配额均有记录，后续可对同主机不同 NUMA 做独立交错实验。

用 NODE_V8_COVERAGE 对完全相同的原版种子另行计数。每组每次启动四个新 worker，剔除第一个更新。逐更新核对受控动作数和全部四席结算，再用原版无插桩的时间作分母。单席两次更新完成 457 场实际 Battle 结算，用时 74.35 秒，约 **6.15 战斗/s**；四席两次完成 143 场，用时 9.50 秒，约 **15.05 战斗/s**。执行 step 的调用数分别为 678 和 1,010。战斗计数含引擎实际实例化并结算的预演或场内战斗。V8 覆盖插桩本身显著减速，因此保留两种计时。[原始调用计数](b200/raw/checks/battle-counters.jsonl)

## 推理和更新

32 个真实 R1 帧的固定库支持吞吐诊断。Small、FP32、batch 8 的端到端 P50 为 eager 5.76 ms、compile 3.03 ms、Graph 1.79 ms；batch 32 分别为 6.06、3.27、2.66 ms。捕获对稳定形状有益，训练中的 batch 会随回合和 actor 完成顺序变化。Graph 实验用固定容量缓冲，实际学习决策仍只计真实行。批量 1024 时 BF16 的推理容量超过 6 万/s，而原版 32 局、小 batch 的完整训练只有 234 个有效决策/s。[推理全表](b200/summary/inference.csv)

同卡 Small、128 局的 FP32 长测，采样用时 101.11/175.75 秒，PPO 用时 73.67 秒，保存 latest.pt 用时 0.96 秒。优化器已占总时长 41.9%；在该样本上，即使固定其他阶段而把整个 PPO 更新时间降为零，整体最多提高约 1.72×。这支持继续优化精确环境和采样，也解释了为何只做 DDP 无法达到 5,000/s。[分阶段时间、消费样本和 RSS](b200/summary/ppo.csv)

![吞吐、延迟、Rust 线程扩展与 GPU 利用率](b200/summary/performance.svg)

BF16 长测中，32 个常驻 worker 加训练器平均消耗 Small 14.27、Tiny 12.71 个 CPU 核的计算时间，绑定集包含 24 个逻辑 CPU。这里按各预热后更新中首末遥测样本的进程树 CPU 时间增量除以采样跨度，再按时长加权。两组峰值进程树 RSS 分别为 16.34 和 17.06 GiB，求和时共享页可能重复计数。[CPU、GPU 与内存汇总](b200/summary/ppo.csv)
