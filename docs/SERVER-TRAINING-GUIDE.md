# Stronghold Gym V3 异机训练

训练从仓库中的冻结裁判启动。机器需要 Git、Bash、Node ≥22、Python ≥3.11、uv 和支持 Rust 2024 edition 及切片 `as_chunks_mut` 的稳定 Rust（本次验证为 1.100.1）。训练和评测均可用 CPU，正式启动前通过 probe 检查目标机的 PyTorch、CUDA、设备、内存和 CPU 配额。

```bash
git clone --branch feat/next-stage-search-expert --recurse-submodules https://github.com/PINKCONCRETE/stronghold-gym.git
cd stronghold-gym
bash scripts/v3_server.sh setup
bash scripts/v3_server.sh probe
bash scripts/v3_server.sh verify
```

setup 安装仓库锁定的 Python 依赖，并从源码构建可选的 Rust 战斗扩展。已有适配集群 CUDA 的环境可直接安装本仓库及其依赖，然后用同一解释器执行下文的 Python 模块。脚本中的 `uv run --no-sync` 使用项目虚拟环境。

## 启动与恢复

先用 Small 在终极同盟从 R1 起局，控制一个席位，另三席使用冻结引擎内置 Bot。每个 update 收集八局完整对局。训练命令由操作者在训练机执行。

```bash
bash scripts/v3_server.sh train --run-dir runs/v3-small --device cuda --model small_4m --decisions 100000
bash scripts/v3_server.sh train --run-dir runs/v3-small --device cuda --model small_4m --decisions 1000000 --resume
```

`--decisions` 是累计学习席决策预算。最后一次更新会完成整批对局，可能超过目标。每批以临时文件写完再替换 `latest.pt`，包含参数、优化器、实际决策数、课程和历史对手索引。恢复点位于完整对局边界。每批随机流由基础 seed 与 update 编号派生。迁移正在运行的实验时，在批次完成后复制整个运行目录，以及通过 `--opponent` 或 `--init-policy` 指定的文件。恢复时使用相同训练参数。

两次独立消融可分别设置 `CUDA_VISIBLE_DEVICES=0` 与 `CUDA_VISIBLE_DEVICES=1`，选择不同运行目录，分别使用 `small_4m` 和 `base_8m`。这两个 preset 共用实体编码和条件动作头。V3 当前每个训练进程使用一台设备；多卡 DDP 的 GPU 基准尚待实现。

| 实验 | 启动参数 |
|---|---|
| A，完整对局 PPO | 默认 `--reward R2` |
| B，课程 PPO | `--curriculum`，依次尝试单人极速、5、10、15、20 和多人终极；按近期单人存活率晋级，按 `--revisit-prob` 混采旧阶段 |
| C，示教初始化 | 增加 `--init-policy /path/to/tactical-bc.pt`，模型结构须与 `--model` 一致。使用带当前编码指纹及来源记录的战术 BC 权重 |
| R0 / R1 | `--reward R0` 固定历史战术奖励初始系数。R1 的第二头学习存活门控的个人绝对伤害，单位百万 |
| R2 / R3 / R4 | R2 用存活和无条件个人占比两头。R3 对训练好的候选执行下节的存活约束选优。R4 增加个人行动轨迹的回合进度奖励，在 `--shaping-decisions` 后降到零 |
| 固定竞争者 | 重复传 `--opponent bot --opponent /path/to/frozen-tactical.pt`。逐局等概率抽一个条目，所有对手席使用这个条目 |
| 历史策略池 | `--learner-seats 2 --history-size 4 --snapshot-every 10`。每十次更新在多人阶段冻结一次模型，最近四个与静态对手混采。每个对手记录权重 SHA-256 |
| 四席 self-play | `--learner-seats 4`。同一网络控制四席，每个席位独立计算终局目标和 GAE |

单人课程中用个人绝对 Boss 伤害区分阵容。默认课程窗口 64 局、晋级生存率 0.55 和旧阶段混采率 0.10 是可调实验值。课程表现单独按 stage 查看。正式竞争评测始终从多人 R1 开始。

## 基准与独立评测

```bash
uv run --no-sync python scripts/bench_battle_batch.py --threads 1
uv run --no-sync python scripts/bench_exact_env.py --repeats 5
uv run --no-sync python scripts/bench_policy_inference.py --device cuda --model small_4m --batches 1 8 32 64
bash scripts/v3_server.sh scan --out runs/scan-small --games 2 4 8 --minibatches 32 64 --device cuda
bash scripts/v3_server.sh eval runs/v3-small/latest.pt --out runs/eval-small --device cuda --games 200 --replays
uv run --no-sync python scripts/replay_competitive.py runs/eval-small/candidate.jsonl
```

scan 实际运行短 PPO 更新，每个配置剔除第一次预热，按每秒学习席决策排序。默认 FP32，可在支持 BF16 的设备加 `--bf16` 比较。`metrics.jsonl` 分列环境受控席动作、学习席决策、非强制决策和优化器消费样本。Bot 引擎内部操作不计入这些决策数。各项吞吐的分母与本机实测见[性能与交接](../research/HANDOFF-V3.md)。

配对选优需要指定 incumbent 和实验预先确定的存活率容忍值。先用开发面板估计可达存活率及精度，再在另一段未见种子上比较。下面的变量取实际路径和允许的**绝对**存活率损失（0.01 表示一个百分点）。

```bash
bash scripts/v3_server.sh eval "$CANDIDATE" --incumbent "$INCUMBENT" \
  --survival-tolerance "$TOLERANCE" --rotate-seats --seed 2001000000 --games 500 --out runs/gate-01 --device cuda
uv run --no-sync python scripts/competitive_matrix.py "$CANDIDATE" "$INCUMBENT" \
  --out runs/matrix-01 --games 200 --device cuda
```

评测逐局保存双方同 seed、同对手、同受控席的结算。`--rotate-seats` 为每个对手轮换四个席位；固定复现可省略此参数从 0 席评测。晋级先看配对存活差异，再看无条件个人占比改善。数据不充分时保留 incumbent。四个 `best_*.pt` 分别按存活、占比、裁判 MVP 率和主线约束选出。输出第一允许败局，裁判 MVP 要求团队胜利，两项分别记录。矩阵每格轮换学习席，另三个席位使用同一冻结对手，两个方向分别计算。正式面板保留作评测。

## 同步与复核

迁移训练时，先在完整更新边界结束进程。以下命令从训练机向操作者指定的 SSH 备份目录复制运行目录，包括日志、课程状态及历史对手。需要在目标机提供相同版本的代码、子模块和外部对手文件。

```bash
rsync -av --partial runs/v3-small/ "$BACKUP_HOST:$BACKUP_DIR/v3-small/"
sha256sum runs/v3-small/latest.pt
uv run --no-sync python scripts/replay_competitive.py research/v3/smoke-replays.jsonl
uv run --no-sync python scripts/search_halving.py --task position --out runs/position-halving.json
```
