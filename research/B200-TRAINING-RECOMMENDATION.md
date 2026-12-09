# B20Z 训练配置与预算

**速度复现用 Small、BF16、每次 128 个完整对局、32 个常驻 Node worker、四学习席、minibatch 512、两个 epoch。** 在同一张 B20Z 上，9 个预热后更新实测 1,377.3 个有效学习席决策/s。追求当前最高实测吞吐可改用 Tiny 和 minibatch 256，实测 1,545.7/s。四席使用同一参数，对手分布与单席加三 Bot 有实质区别。这两组从随机权重开始的短测均未观察到个人 Boss 伤害或存活；进入长训练前，应先用固定 Bot 或已有的兼容权重验证能产生非零的终局目标。[配对加速与训练指标](B200-OPTIMIZATION-REPORT.md)

## 在本次服务器环境复现

以下命令使用本次独立 venv。GPU 3 的 PCI 地址为 AF，复现前核对当时有使用权限且空闲的卡。训练入口会校验规则和编码。脚本为每个短基准创建新目录、检查物理 GPU 和 CUDA PCI 映射，并对实际更新次数设上限。GPU 2 留给已有保活进程。

```bash
set -euo pipefail
export EXP=/root/stronghold-v3-bench-20261209-1437
source "$EXP/env.sh"
cd "$EXP/opt"
export PYTHONPATH="$PWD/src"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nvidia-smi --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv
trial=$(mktemp -d "$EXP/reconfirm.XXXXXX")
taskset -c 144-167 python scripts/bench_ppo_resources.py \
  --out "$trial/small" --gpu 3 --updates 10 -- \
  --device cuda --model small_4m --reward R2 --seed 2042 \
  --learner-seats 4 --games-per-update 128 --env-workers 32 \
  --reuse-workers --ready-first --cuda-graphs --bf16 \
  --epochs 2 --minibatch 512 --loss-metrics
```

同机训练入口如下，可直接验证 PPO 或恢复实验。恢复使用同一 run-dir，保留原来的种子、模型、席位、并行、采样和精度参数，追加 `--resume`，并提高累计更新或决策上限。恢复点在完整 update 边界。ready-first 的随机流受 worker 完成顺序影响，重复启动可复现配置和统计口径，采样轨迹可能不同。

```bash
taskset -c 144-167 python -m ash_rl.competitive_ppo \
  --run-dir "$trial/small-train" --device cuda --model small_4m \
  --seed 2042 --reward R2 --learner-seats 4 --games-per-update 128 \
  --env-workers 32 --reuse-workers --ready-first --cuda-graphs --bf16 \
  --epochs 2 --minibatch 512 --snapshot-every 0 --loss-metrics \
  --decisions 250000 --max-updates 10
```

若目的为验证初始策略在原生 Bot 对手下的奖励覆盖，可从 4 局、单学习席、Small FP32、MB128 的短基准起步。该实测约 28.8 个有效决策/s，8 个测量局中有 1 次学习席存活并到达 Boss。对比相同 seed 的优化前后时，跟踪逐席存活、个人占比、对局长度和有效决策比例。历史 15.76M v4.2 权重目前缺少已验证路径，以下命令不依赖该文件。

```bash
taskset -c 154-165 python scripts/bench_ppo_resources.py \
  --out "$trial/one-seat" --gpu 3 --updates 4 -- \
  --device cuda --model small_4m --reward R2 --seed 2042 --learner-seats 1 \
  --games-per-update 4 --epochs 2 --minibatch 128 \
  --reuse-workers --ready-first --cuda-graphs --loss-metrics
```

## 有效决策预算的理论时间

按实测计数和除以时间和，以固定有效决策率外推。每次 latest.pt 的保存已计入；独立评测、历史快照、数据备份、环境安装、冷启动和装载未计入。JSONL 日志输出也在训练器 elapsed_s 边界之外。训练越过一个完整批次才停，`--decisions` 接受原始学习席预算。策略学会存活后每局回合、单位数和 Boss 计算都可能增加。

| 有效学习席决策 | Small BF16，1,377.3/s | Tiny BF16，1,545.7/s |
|---:|---:|---:|
| 100 万 | 12.1 分钟 | 10.8 分钟 |
| 1,000 万 | 2.02 小时 | 1.80 小时 |
| 1 亿 | 20.17 小时 | 17.97 小时 |
| 10 亿 | 8.40 天 | 7.49 天 |

以最快复验值计，5,000/s 仍需 **3.23×**，10,000/s 需 **6.47×**，50,000/s 需 **32.35×**。四种 Rust 固定战斗和大批 GPU forward 已有充足的局部吞吐，但没有证据可将两者直接换算为整局 PPO 吞吐。

## 下一阶段

1. 用覆盖早中晚回合、普通淘汰、Boss 和隐藏 Boss 的固定动作带扩大 Node 裁判面板，按每局而非每帧切分；在每个动作边界比对 RNG、卡池、合法集、观测和归属。已验证的 LP 分配先接入真实 Boss 结算。[Rust 覆盖矩阵](B200-OPTIMIZATION-REPORT.md)
2. 优先移植和对拍 Node 栈中采样较多的单位更新、目标选择、阻挡和 Buff，串起经营、多人调度和精确原生观测。以真实终局 PPO 的有效决策/s 作为原生向量 Gym 的接入指标。[CPU/GPU 时间线](B200-PROFILING-REPORT.md)
3. 用固定对手和留出种子验证存活及个人无条件伤害占比，再选择课程、权重初始化或扩大交互预算。单策略多 GPU 增益目前很小，闲卡优先用于独立配对实验；达到高比例 learner 计算的配置再实测 DDP。

## 重建证据

在仓库根目录使用 Python、NumPy 和 Matplotlib 运行以下命令。生成文件包括 PPO 分项、Rust 扩展效率、推理延迟、各回合耗时、Node CPU 样本和可缩放的时间线图。

```bash
python scripts/summarize_server_performance.py research/b200
```

服务器上可用同一冻结面板复查复用 worker 的规则一致性、资源曲线和精度采样。以下第一、二条使用 CPU。第三条读取本次实验训练出的 Small 权重，沿用上面核对过的 GPU 选择。

```bash
python scripts/check_pool_replay.py research/v3/smoke-replays.jsonl
python scripts/soak_competitive_replays.py research/v3/smoke-replays.jsonl --seconds 900
python scripts/check_policy_distribution.py \
  "$EXP/confirm/optimized-w32/train/latest.pt" research/v3/smoke-replays.jsonl
```

在原版 checkout 复测时，使用性能分支的 benchmark 脚本绝对路径，并显式将 PYTHONPATH 指向原版 src。原始 command.json、stdout.log 首行的训练 spec 及 GPU 指标与每组结果并存。Rust 用 `scripts/bench_verified_rust.py --threads 1 --batch 1024`，GPU 用 `scripts/bench_sampled_policy.py --model small_4m`；运行后者前绑定空闲 GPU。精确调用计数的做法是在原版新建 worker 的训练进程设置独立 NODE_V8_COVERAGE 目录，使用 `scripts/count_profiled_battles.py COVERAGE INSTRUMENTED_METRICS BASELINE_METRICS` 校验后合并。所有生产检查点保留在训练机独立目录。[基线与环境](B200-PERFORMANCE-BASELINE.md) · [原始数据](b200/raw)
