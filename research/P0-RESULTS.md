# 三期下半 P0 交接与服务器复现

2026-12-09。本轮问题是，在相同合法动作中，允许多次调用精确模拟器的搜索教师能否给出比 Bot 或 PPO 更好的战术决定。固定朝向题的收益可以由保持原朝向完全解释；真实 Bot 接管对照尚未观察到减少漏怪或扣血。下一步先收集有实际决策差异的失败局面。

## 规则与已有组件

| 身份 | 本次核对值 |
|---|---|
| Gym 起点 | `0948ba189524462c233482e0bedde92006cee97e` |
| 试玩目录 ash-play | `1247423f47e4e53b936be905034b06eb56b45424` |
| Gym 子模块 | `f25db97670dc3562e12d36600449f99dc8d8e020`，已在个人引擎 fork 的 `sim/ash-v311-dec08` 发布 |
| 规则版本、内容指纹 | `act3autochess@V3_1_1`，`c34eb5cad6b7b525feb2ea43d44f72c3c928c82cf40475d6d5f4c13a57943f30` |
| 评测配置指纹 | 四席固定题 `b1f9fd601fcec955be9a40f607cfe4418efb7afeb6d44ad501d90237739dd499`；单人规程 5 接管 `a044bdde52d50ff21a2b6d48bb9f6dae9373502ab59de35195add2726e6a82e9` |

用引擎自身的内容哈希算法分别重算 Gym、ash-rules 和 ash-play，三份结果相同。评测配置指纹另含 worker、观测和对局设置。冻结怪组、隐藏分、悬赏、成长、狂躁、Boss 及共享血池补丁。单人 20 采用同盟终极成长序列，仍为 **[ASSUMED]**。旧模型和分片保留原身份，15 份来源指纹缺失的历史分片继续隔离。

生产环境和评测裁判沿用 Node。战术策略使用 `tactical_v4_2` 与 `primary → arg_slot → arg_dir`；`surrogate_v4_2`、人类对局导入、BC、配对晋级、录制器和实际游戏 HUD 接口均已存在。搜索试验全程用精确战斗。源码调研、历史训练证据、Rust 逐 tick 对拍与吞吐、决策点保存恢复分别见[调研报告](NEXT-STAGE-RESEARCH.md)、[PPO 复盘](PPO-FAILURE-AUDIT.md)、[Rust 阶段 2](RUST-STAGE2.md)、[分支接口和验收](EXACT-BRANCH.md)。

## 搜索对照

M12 上各建一个两人阵型，分别只允许同格转向、一个干员局部移动及转向、一个装备选携带者。三方都受相同题目和合法动作集约束。搜索对所有候选复用独立的 1 或 4 个未来样本（31001–31004），依次最小化 LP 损失、漏怪数，再最大化击杀数。同分取枚举首项。精确战斗的波次在公开地图条件下重采样，战斗随机流逐样本派生。搜索不接收裁判的 seed、商店、卡池、实际未来敌群或私有快照。

Bot 调用原生 `planLayout` / `itemTarget`，PPO 按合法完整三元组的联合对数概率选动作，随机基线在同集合均匀抽样。每题在 16 个与搜索独立的未来上配对检验（71001–71016）。三题共三个固定阵型，复用未来样本不能增加阵型数。下表为本轮平均掉血，越低越好。

| 固定题 | 搜索 1 样本 | 搜索 4 样本 | Bot | 随机合法 | 战术 PPO smoke | 保持原布局 |
|---|---:|---:|---:|---:|---:|---:|
| R3 朝向 | 0.3125 | 0.3125 | 2.1875 | 2.4375 | 3.3125 | 0.3125 |
| R4 站位 | 4.8125 | 6.0625 | 5.8125 | 5.6875 | 5.6875 | 5.4375 |
| R5 穿装 | 9.1250 | 9.1250 | 9.1250 | 9.1875 | 9.1250 | 题目要求穿装 |

朝向两种预算都选择原朝向；相对 Bot 有 12 次少掉血、4 次平。站位相对 Bot，1 样本为 11 胜 4 平 1 负，4 样本为 3 胜 5 平 8 负。穿装的两种预算都是 1 胜 14 平 1 负。在少量样本上对 80 个站位三元组选最优，候选排序随采样改变。每个候选的结果、样本方差、具体动作及校验摘要均已保存。[逐候选与逐局记录](search-pilot.json)

| 生成一个搜索决定 | 战斗调用数（1 / 4 样本） | 本机秒/决定 | 本机决定/秒 | 4 样本各候选的 LP 样本方差范围 |
|---|---:|---:|---:|---:|
| 朝向 | 4 / 16 | 0.104 / 0.223 | 9.58 / 4.48 | 0.25–3.58 |
| 站位 | 80 / 320 | 1.037 / 4.958 | 0.96 / 0.20 | 0.25–2.25 |
| 穿装 | 2 / 8 | 0.040 / 0.143 | 24.70 / 7.00 | 0.25–0.25 |

这些计时为已启动 worker 的单次运行，包含合法候选生成、IPC 及完整试算。候选间共享随机样本，1 样本的方差不可估。实际标签的可用率还要扣除全平与低置信局面。

**原对局检验。** 用 Bot 起局，将地图、回合和在场干员的 ID、格子、朝向交给教师。教师在默认配置上重建近似棋盘，未纳入盟约、指令或隐藏池；裁判回到原始完整对局，实际执行各方法建议的转向，并推进到结算。Bot 基线保留它接管前的朝向。R3 的 8/8 局及 R6 的 7/8 局符合当前条件，所有已执行局面中，搜索、Bot、随机、PPO 均为零漏怪、零扣血。R6 的 1 个超出棋盘支持范围的局面已登记跳过。R3 有 6/8 局的四个方向连教师的样本分都完全相同，首项打破并列会人为偏向 RIGHT。这些样本适合测试重放与识别平局，不能给单一朝向提供监督证据。[R3 接管记录](search-handover.json) · [R6 接管记录](search-handover-r6.json)

**PPO 身份。** 战术对照使用本地验证权重，1,196,181 个可训练参数、512 个环境决策、8 次更新、3 个完成的 episode。本次 smoke 的闭环速率约 61 步/秒。历史 15.76M 步 v4.2 冠军权重未在本机取得。有实体文件的 Phase 2 full latest（99,823,122 个状态字典标量）按其原宏动作接口在新规则独立复测，终极同盟 3 局中 PPO、Bot、随机均 0 胜，平均过 13、11、9 轮。各代模型的动作语义和评测题不同，跨接口排名仍缺数据。

## 服务器复现

本地验收为 Python 全量 152 项通过，Cargo 的逐 tick Oracle 和战斗中途克隆两项通过；Cargo fmt、Clippy、Python Ruff lint 与本次涉及的七个 Python 文件的严格类型检查和格式检查均通过。全库格式检查还有 17 个既有文件待格式化，全库 mypy 在四个既有测试文件中报 9 项错误。

使用 Node ≥22、支持 2024 edition 的 Rust 和 Python ≥3.11。以下命令在 Linux 执行，`CKPT` 指向服务器上的三段战术策略权重。旧宏动作权重走 `ash-bench`。复现表中 PPO 数值需要相同权重，两个评测入口会记录实际加载文件的 SHA-256。本仓库分发代码及评测 JSON；权重由训练机管理。

```sh
git clone --branch feat/next-stage-search-expert --recurse-submodules https://github.com/PINKCONCRETE/stronghold-gym.git
cd stronghold-gym
git rev-parse HEAD
git -C third_party/stronghold-protocol rev-parse HEAD
uv sync --frozen --extra data --extra sim --extra rl --extra dev
uv run --no-sync ash-check-compute
cargo test --locked
uv run --no-sync pytest tests/test_exact_branch.py tests/test_stronghold_bench.py tests/sim_mechanics

export CKPT=/path/to/tactical/checkpoint.pt
uv run --no-sync python scripts/search_pilot.py --checkpoint "$CKPT" --out pilot.json
uv run --no-sync python scripts/search_bot_handover.py --checkpoint "$CKPT" --out handover-r3.json
uv run --no-sync python scripts/search_bot_handover.py --checkpoint "$CKPT" --round 6 --seed-start 53001 --seeds 8 --out handover-r6.json
```

本地 smoke 使用的配置如下，供复现实验配置。GPU 实现和依赖版本会影响权重。云端正式训练另按实际硬件选择 PyTorch/CUDA，并记录 GPU 利用率。

```sh
ash-v4-train --game-version act3autochess@V3_1_1 --model-preset tiny_1m \
  --num-envs 2 --num-steps 32 --total-timesteps 512 --minibatch-size 32 \
  --update-epochs 1 --critic-warmup-updates 0 --kl-anchor-coef 0 --kl-anchor-final 0 \
  --surrogate-prob 0 --surrogate-prob-final 0 --endgame-prob 0 --no-multi-env \
  --bot-rehearsal 0 --device cuda --seed 7319 --save-every-updates 0 \
  --checkpoint-dir runs/next-stage-p0-smoke
```

## StrongholdBench 与下一轮训练

正式套件仍有经济、朝向、联防、R14 装备四题。本轮新增的是三个合成开发局面和两批 Bot 接管探针。评测 JSON 标有 `training_allowed=false`，这些 seed、决策前缀和搜索标签从训练池剔除。100–200 道独立题、1万–10万条搜索监督、BC、课程晋级和完整 Rust Gym 均未完成。

下一次从 **真实漏怪的中期对局** 入手。用独立日志按原始 match 分训练/开发/最终评测，抽取失败前一个准备阶段，同时随机保留一组正常起局，分别报告跳过率、全平率和相对“保持现状”的配对收益。将棋盘投影补到实际携带装备、技能与可见的波次提示，对同一公开局面用两组互不重叠的未来检查候选排序。先验证教师对独立局面的优势，再采集软标签及置信区间。后续标签保留来源、指纹、合法集合、match ID、各候选分布和成本。

| 服务器实验 | 初始策略 | 课程与评测 |
|---|---|---|
| A 纯 PPO | 随机初始化 | 固定目标难度，作为同预算基线 |
| B 课程 PPO | 与 A 同初始化 | 候选顺序：单人 5、10、15、20，再同盟固定 Bot；晋级由独立成功率与配对评测控制 |
| C Bot BC + 课程 PPO | 训练拆分的 Bot 轨迹 BC | 复用 B 的课程，独立记录 BC 有效样本及 CPU/GPU 时间 |
| D 搜索 BC + 课程 PPO | 经留局验证的教师软标签 BC | 复用 B 的课程与 C 的 BC 预算，额外报告搜索调用数、耗时及标签保留率 |

先固定相同参数规模、可见观测、合法掩码、环境交互数、训练种子和终局评测种子，再重复比较实际约 4M / 8M 两档模型。单人课程调度需要接入现有以同盟为默认模式的 v4 trainer。单席、四席和后期接管分别给出通关率、达到回合、剩余 LP、Boss 进度和配对区间，团队结局按局计数。性能分别记深度搜索标签/秒、决策步/秒和完整训练步/秒。只有 D 的教师在学生实际遇到的局面上有可重复收益，才进入搜索蒸馏和下一轮 Expert Iteration。
