# 安装、训练与复验

[项目首页](../README.md) · [评测协议](../arena/README.md) · [公开排行榜](https://stronghold-gym.orange-plum-1707.chatgpt.site/)

## 快速开始

只接入策略时可从 [Gymnasium 快速接入](ai-gym.md) 开始。下文介绍四席榜单和训练工具。

准备 Git、Node.js 22.15 或更高版本和 [uv](https://docs.astral.sh/uv/)。以下是 CPU 路线。使用递归克隆，GitHub 自动生成的源码压缩包不含规则子模块。

```sh
git clone --recurse-submodules https://github.com/PINKCONCRETE/stronghold-gym.git
cd stronghold-gym
npm ci --prefix third_party/stronghold-protocol --omit=dev --ignore-scripts
uv sync --locked --python 3.11 --extra sim --extra data --extra dev
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install tensorboard
```

已有仓库请先切到包含 `arena/` 的版本，执行 `git submodule update --init --recursive`。安装时保留 `--ignore-scripts`，后续命令使用 `--no-sync` 以保留手动安装的 PyTorch。

### 重放同一局面

```sh
uv run --no-sync ash-stronghold-bench --puzzle facing --action 48 10 3
uv run --no-sync ash-stronghold-bench --puzzle facing --action 48 10 1
```

两个动作都让第 2 名干员留在第 10 号格。最后一个整数分别表示左和上。分数是**本席该波总伤害**。去掉所有参数会运行四道题各自的参考动作，参考动作可能选择另一名干员。

### 四人协作

使用 [四席策略接入指南](../arena/README.md) 运行完整开局。策略示例和训练示例各自独立，训练产物不会自动登榜。

### 训练一局并复放

示例从随机初始化的 Tiny 策略开始，单席对战三名 Bot，做一次 PPO 更新。在空的输出目录上运行。训练完成后可在 `runs/preview-cpu/` 中查看 `latest.pt`、`metrics.jsonl` 和完整动作记录。

```sh
uv run --no-sync python -m ash_rl.competitive_ppo --run-dir runs/preview-cpu --model tiny_1m --device cpu --seed 752001 --learner-seats 1 --opponent bot --games-per-update 1 --epochs 1 --minibatch 64 --max-updates 1 --save-replays
uv run --no-sync python scripts/replay_competitive.py runs/preview-cpu/replays-1.jsonl
```

复放器核对动作合法性、四席结算和终局。成功时显示 `Verified 1 complete exact matches`。该例用于验证安装和训练流程。策略强弱请用独立种子评测。

## 研究与开发

- **新策略实验**　先按 [Rust 环境工作流](native-workflow.md)检查规则提交和所需范围。原生入口会记录受阻的动作和机制。整局测试请单列后端、完整对局数与规则提交。

- **裁判和加速**　单人 20 难和四席第一季分别使用 ca1fe23d 与 f25db976，详见[裁判配置](ai-gym.md#高保真模拟)。原生模拟覆盖部分已验证场景。使用 Rust 扩展时，安装支持 Rust 2024 的稳定工具链，执行 `uv run --no-sync python scripts/v7/install_native.py`。详见[构建与复验](../research/v7/RUNBOOK.md)。
- **模块分工**　`ash_core` 定义状态和动作，`ash_data` 处理版本数据，`ash_sim` 提供仿真环境，`ash_rl` 实现策略、训练与评测。实机接入由独立项目 `arknights-harness` 维护。

<details>
<summary>开发检查、扩展测试与本地真人对局导入</summary>

### 检查与扩展

```sh
uv run --no-sync python scripts/check_release_files.py
uv run --no-sync ruff check src tests arena
uv run --no-sync ruff format --check src tests arena
uv run --no-sync mypy --strict src tests
cargo test --locked -p ash-sim
uv run --no-sync python -m pytest -ra
uv run --no-sync python -m pytest -ra arena/test_open32.py
```

完整测试需要安装上述原生扩展。缺少 CUDA、选配的 15 场战斗记录或带录制功能的开发部署时，相关测试会标为跳过。复验旧版记录可设置 `ASH_TEST_HUMAN_JOURNAL` 指定本地文件，另可通过 `SP_DEV_PLAY_ROOT` 和 `SP_HUMAN_REPLAY_DIR` 指定录制器和输出目录。

- 多批完整对局、断点续训和配对评测见[训练指南](../docs/SERVER-TRAINING-GUIDE.md)。
- 常规 Gym 基线可用 `uv run --no-sync ash-bench --help` 和 `uv run --no-sync ash-train --help` 查看。历史多卡训练例子见[B20Z 指南](../docs/b20z_training_guide.md)。
- 研究文档的历史命令与公开测试样例范围见[复验材料说明](../research/README.md)。

### 导入本地真人对局

在相邻的 `stronghold-dev-play` 开局后，服务端会把每局写到 `../human_replays/`。打完后在 gym 根目录运行，`--out` 指定本次新建的数据目录。

```powershell
.\.venv\Scripts\ash-human-import --inputs ..\human_replays --out ".\runs\human-$(Get-Date -Format yyyyMMdd_HHmmss)"
```

每次转换只选同一套规则的记录。默认导入保留 `f25db976` 的内容校验。其他已登记版本用 `--protocol-root` 指定对应的干净引擎目录，动作和羁绊还原都先校验源文件与记录里的内容指纹。旧记录保留原来的 `cs`。不同规则的样本分目录保存，训练读取仍会拒绝和当前数据要求不符的分片。

| 记录来源 | 选择的裁判 |
| --- | --- |
| 历史默认记录、四席 S01 | `third_party/stronghold-protocol` |
| 当前单人 20 级 | `third_party/stronghold-protocol-solo` |
| RC3 单人 20 级 | [8772b8fc](https://github.com/sganggs/Stronghold-Protocol/commit/8772b8fc778f38d7cbeb5e588c0f8bd5d81d22d4) 的干净检出 |
| 保留原有倍率的修正版录制 | [f609299c](https://github.com/PINKCONCRETE/Stronghold-Protocol/commit/f609299c537f34bae314fa17a6f78d92214b1a92) 的干净检出 |

同一游戏版本号可以对应不同的战斗规则。先按录制来源选择裁判，遇到指纹不一致时核对版本，切勿改写日志头。

```powershell
.\.venv\Scripts\ash-human-import --inputs .\journals\solo --protocol-root .\third_party\stronghold-protocol-solo --out .\runs\solo-review
```

默认规则的 `bc/` 可以直接交给 `ash-v4-bc`，`surrogate/` 可以直接交给 `ash-surrogate-train`。每条样本的 `rows.jsonl` 都能定位到原局的玩家和动作序号或战斗 ID。`matches.jsonl` 保留对局配置、结果和按座位计算的终局回报。转换器检查三阶段动作与观测中的掩码，并统计 v4 无法表达的原始操作。

中断或弃局仍能提供已结算的战斗样本；可编码的人类动作放在 `actor_only/`，供不训练价值头的模仿学习使用。保留原始 JSONL，待重连结算后可以重新转换。

</details>

## 致谢与来源

- [sganggs/Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol) 及贡献者提供核心规则引擎、战斗模拟、内置 Bot 和数据工具。项目通过两个固定子模块使用这套裁判。
- [Stardust-minus/Stronghold-RL](https://github.com/Stardust-minus/Stronghold-RL) 启发了 Node 与 Python 的通信、实体建模与布阵打分。
- [Kengxxiao/ArknightsGameData](https://github.com/Kengxxiao/ArknightsGameData)、[ArknightsAssets/ArknightsGamedata](https://github.com/ArknightsAssets/ArknightsGamedata)、PRTS Wiki、黑蓑影卫攻略组和社区实测贡献者为版本更新和机制核对提供参考。
- [arknights-stronghold-ai](https://github.com/bluenight258/arknights-stronghold-ai) 提供了同方向的研究参考。[RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) 启发了单项任务展示与提交协议。本榜使用本项目生成的离线对局记录。

## 参考项目、版本升级与机制审计

- 全部外部开源参考、许可协议与洁净室红线见 [REFERENCES.md](../REFERENCES.md) 与 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。
- 机制还原度与差异审计见 [docs/mechanics_diff_audit.md](../docs/mechanics_diff_audit.md)。
- 新赛季 / 新序列升级与数据编译流程见 [docs/version_update_workflow.md](../docs/version_update_workflow.md)。

## 许可与说明

项目源码采用 [GPL-3.0-or-later](../LICENSE)。本项目为非官方同人研究项目，与上海鹰角网络科技有限公司及发行方无关联。游戏名称、设定、文本、美术和相关数据的权利归各自权利人所有。更多信息见 [第三方声明](../THIRD_PARTY_NOTICES.md)。
