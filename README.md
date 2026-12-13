# stronghold-gym

**v0.2.0-rc.1 · 源码预览**　使用 Git 克隆并初始化子模块。GitHub 的自动源码压缩包不含规则子模块。原生模拟仅覆盖已验证的战场和开局，完整训练、评测采用冻结的 Node.js 引擎。模型权重和本机分片需自行训练或准备。请从[快速开始](#快速开始)安装。

**V7.5 性能进展**　Rust Gym 支持批量选牌、经营与分组 CUDA 推理，扩展可按本机进行采样优化。完整对局仍使用冻结 Node 裁判，支持多批独立推进、普通战场并行和 PPO 分组采样。安装依赖后用 `uv run --no-sync python scripts/v7/install_native.py` 构建通用扩展。参见 [适用范围](research/v7/STATUS.md)、[本机性能](research/v7/PERFORMANCE.md) 和 [复验命令](research/v7/RUNBOOK.md)。

**V7.5 小规模训练**　[单席 PPO 与 64 对固定种子评测](research/v7/LEARNING.md) 从 Small 行为克隆模型开始。留出集个人存活由 23/64 降到 16/64，配对判定为 `HOLD`，保留原权重。

**V3 个人竞争训练**使用冻结的 Node 裁判、公开战术观测和逐席终局收益。默认模型有 3,822,933 个参数。异机安装、训练、恢复和评测见[服务器指南](docs/SERVER-TRAINING-GUIDE.md)。Rust 覆盖与实测结果见[V3 交接](research/HANDOFF-V3.md)。

面向《明日方舟》**《卫戍协议：规程》——终极模拟（最高难度）与同盟模拟（1–4 人联机协作）**的数据驱动版本更新管线、独立无头高保真仿真环境与多智能体强化学习（RL）研究框架。

> **免责与版权声明**：本项目采用 **GNU GPL-3.0-or-later** 协议开源，仅限非商业同人学习与强化学习研究，与上海鹰角网络科技有限公司（Hypergryph）及各区发行方无任何关联。《明日方舟》的游戏名称、数值表、文本与美术版权归原版权方所有。本仓库不分发任何官方原始解包数据或美术图片，相关数据需用户通过 `ash-data` 管线在本机按需同步。

## 与 `arknights-harness` 的分工

本项目与真机接入层仓库 `arknights-harness`（Apache-2.0）分离维护：

- **`stronghold-gym`（本仓库，GPL-3.0-or-later）**：负责从官方数据结构编译版本无关 IR、驱动无头确定性仿真环境（支持《卫戍协议·规程·序列Ⅰ》常规 30 帧 / Boss 阶段 20 帧配置、索敌仇恨、共享卡池/波次/机变生成逻辑、终极模拟急行军移速倍率与同盟模拟联防/血量合并），并在单卡（RTX 4060）或多卡 GPU（如 4× B20Z）上执行大规模 RL 训练。
- **`arknights-harness`（配套仓库，Apache-2.0）**：负责 MuMu 模拟器 12 + ADB 真机控制、70s/30s/16s 硬实时倒计时守卫、增量视觉感知与实机战报回流。

## 四层单向架构

1. `ash_core`：Pydantic v2 状态/动作/配置契约与 `ParitySample` 定义（零内部依赖）。
2. `ash_data`：版本更新数据管线（本地拉取 `ArknightsGameData` → 编译标准 IR → 版本 Diff 审计与 `NEEDS_HANDLER` 未覆盖机制扫描）。
3. `ash_sim`：独立仿真与 RL 环境层（抽象 `SimBackend` 接口，首期对接剥离 UI 后的 `Stronghold-Protocol` 无头确定性内核；内置 30 帧 / Boss 20 帧步长调度、索敌仇恨引擎与 `PettingZoo`/`Gymnasium` 接口）。
4. `ash_rl`：策略基线、Masked PPO + Entity Transformer + Placement Picker、混合队友池训练、硬件算力预检（`ash-check-compute`）与 Sim-to-Real 战报比对器（`parity.py`）。

## 快速开始

使用 Git、Node.js 22 或更高版本、uv 和支持 Rust 2024 的近期稳定工具链。首次运行需要联网获取依赖。以下示例使用 CPU 和 Python 3.11，适用于 PowerShell 和 Bash。已在仓库根目录时跳过前两行。

```sh
git clone --branch v0.2.0-rc.1 --recurse-submodules https://github.com/PINKCONCRETE/stronghold-gym.git
cd stronghold-gym
git submodule update --init
npm ci --prefix third_party/stronghold-protocol --omit=dev --ignore-scripts
uv sync --locked --python 3.11 --extra sim --extra data --extra dev
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install tensorboard
uv run --no-sync python scripts/v7/install_native.py
```

完整对局只需 Node 裁判。使用 Rust 开局与批处理时执行最后一行，Cargo 会在本机生成规则表。若使用 CUDA，按驱动与设备选择对应的 PyTorch 包。本机验证使用 PyTorch 2.11.0+cu128。完整的安装和性能选项见[构建与复验](research/v7/RUNBOOK.md)。

### 训练一局并复放

示例从随机初始化的 Tiny 策略开始，单席对战三名 Bot，做一次 PPO 更新。在空的输出目录上运行。训练完成后可在 `runs/preview-cpu/` 中查看 `latest.pt`、`metrics.jsonl` 和完整动作记录。

```sh
uv run --no-sync python -m ash_rl.competitive_ppo --run-dir runs/preview-cpu --model tiny_1m --device cpu --seed 752001 --learner-seats 1 --opponent bot --games-per-update 1 --epochs 1 --minibatch 64 --max-updates 1 --save-replays
uv run --no-sync python scripts/replay_competitive.py runs/preview-cpu/replays-1.jsonl
```

复放器核对动作合法性、四席结算和终局。成功时显示 `Verified 1 complete exact matches`。该例用于验证安装和训练流程。策略强弱请用独立种子评测，参见[小规模对照结果](research/v7/LEARNING.md)。

### 检查与扩展

```sh
uv run --no-sync python scripts/check_release_files.py
uv run --no-sync ruff check src tests
uv run --no-sync ruff format --check src tests
uv run --no-sync mypy --strict src tests
cargo test --locked -p ash-sim
uv run --no-sync python -m pytest -ra
```

完整测试需要安装上述原生扩展。缺少 CUDA、选配的 15 场战斗记录或带录制功能的开发部署时，相关测试会标为跳过。复验旧版记录可设置 `ASH_TEST_HUMAN_JOURNAL` 指定本地文件，另可通过 `SP_DEV_PLAY_ROOT` 和 `SP_HUMAN_REPLAY_DIR` 指定录制器和输出目录。

- 多批完整对局、断点续训和配对评测见[训练指南](docs/SERVER-TRAINING-GUIDE.md)。
- 常规 Gym 基线可用 `uv run --no-sync ash-bench --help` 和 `uv run --no-sync ash-train --help` 查看。历史多卡训练例子见[B20Z 指南](docs/b20z_training_guide.md)。
- 研究文档的历史命令与公开测试样例范围见[复验材料说明](research/README.md)。

## 导入本地真人对局

在相邻的 `stronghold-dev-play` 开局后，服务端会把每局写到 `../human_replays/`。打完后在 gym 根目录运行，`--out` 指定本次新建的数据目录。

```powershell
.\.venv\Scripts\ash-human-import --inputs ..\human_replays --out ".\runs\human-$(Get-Date -Format yyyyMMdd_HHmmss)"
```

`bc/` 可以直接交给 `ash-v4-bc`，`surrogate/` 可以直接交给 `ash-surrogate-train`。每条样本的 `rows.jsonl` 都能定位到原局的玩家和动作序号或战斗 ID。`matches.jsonl` 保留对局配置、结果和按座位计算的终局回报。转换器检查三阶段动作与观测中的掩码，并统计 v4 无法表达的原始操作。

中断或弃局仍能提供已结算的战斗样本；可编码的人类动作放在 `actor_only/`，供不训练价值头的模仿学习使用。保留原始 JSONL，待重连结算后可以重新转换。

## 致谢（Acknowledgements）

本项目的离线仿真与数据管线建立在以下优秀开源项目和社区研究工作之上，特此诚挚致谢：

- **[sganggs/Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol)**（GPL-3.0-or-later）：本项目最核心的仿真底座。原作者与社区贡献者不仅完整复刻了《卫戍协议：盟约》与 **《卫戍协议·规程·序列Ⅰ》（`act3autochess@V3_1`）** 的 283 个手写干员技能、61 个策略指令与 4 位新领袖，还基于客户端反汇编与实测录像还原了官方出怪算法（`RandomEnemyGenerater`）、寻路流场（`Torappu.Battle.SPFA`）、接触阻挡半径、共享卡池库存、高胜率基线人机以及完整的跨版本数据构建工具链，极大节省了本项目从零重建模拟器的工作量。
- **[Stardust-minus/Stronghold-RL](https://github.com/Stardust-minus/Stronghold-RL)**（GPL-3.0-or-later）：在 Node↔Python IPC 桥接、Entity Transformer 建模与空间布阵打分器思路上提供了重要启发。
- **[Kengxxiao/ArknightsGameData](https://github.com/Kengxxiao/ArknightsGameData)** & **[ArknightsAssets/ArknightsGamedata](https://github.com/ArknightsAssets/ArknightsGamedata)**：长期维护的明日方舟游戏数据上游，使版本升级工作流得以持续复现。
- **PRTS Wiki** 与 **黑蓑影卫攻略组**及社区实测录像贡献者：提供了大量高难终极模拟机制、卡池与怪组考据资料。

## 参考项目、版本升级与机制审计

- 全部外部开源参考、许可协议与洁净室红线见 [REFERENCES.md](REFERENCES.md) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- 机制还原度与差异审计见 [docs/mechanics_diff_audit.md](docs/mechanics_diff_audit.md)。
- 新赛季 / 新序列升级与数据编译流程见 [docs/version_update_workflow.md](docs/version_update_workflow.md)。
