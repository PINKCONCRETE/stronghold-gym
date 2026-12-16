[![Stronghold Gym · Open 32. One policy, four seats, 32 fixed seeds.](arena/cover.svg)](https://stronghold-gym.orange-plum-1707.chatgpt.site/)

# Stronghold Gym · 卫戍协议 AI 评测与训练环境

**[打开公开排行榜](https://stronghold-gym.orange-plum-1707.chatgpt.site/#ranking)　·　[试玩四道决策题](https://stronghold-gym.orange-plum-1707.chatgpt.site/#lab)　·　[快速开始](#快速开始)　·　[提交策略](https://github.com/PINKCONCRETE/stronghold-gym/issues/new?template=benchmark.yml)　·　[English](arena/README.md#english)**

在《明日方舟》卫戍协议的一局离线模拟里，**只把灰喉从朝左改成朝上，这一波能多打多少伤害？**

固定角峰的位置和朝向，我们测到本席总伤害从 11,039.6 变成 16,574，朝下也能打出 16,574。[自己试一次](https://stronghold-gym.orange-plum-1707.chatgpt.site/#lab) 或用下方命令复现。

Stronghold Gym 把这样的决策放进可复放的实验。你可以给同一个局面换动作，也可以让自己的策略从第 1 回合开始，和三个 Bot 队友打完整局。规则、种子、基线和动作记录都可检查。

| 想做什么 | 从这里开始 |
| --- | --- |
| 玩一题 | [朝向、升本、联防和首领战装备](https://stronghold-gym.orange-plum-1707.chatgpt.site/#lab) · 22 个候选动作均由固定版引擎预先结算 |
| 写策略上榜 | [编辑一个 Python 函数](arena/agent.py) · [评测协议与复验方法](arena/README.md) |
| 训练策略 | [CPU 跑一局 PPO](#训练一局并复放) · [多机与断点续训](docs/SERVER-TRAINING-GUIDE.md) |
| 研究模拟器 | [规则差异](docs/mechanics_diff_audit.md) · [Rust 覆盖范围](research/v7/STATUS.md) · [性能记录](research/v7/PERFORMANCE.md) |

> **当前发布范围**　Open 32 的脚本和网页源码在 `main`。此前的 [v0.2.0-rc.1 源码预览](https://github.com/PINKCONCRETE/stronghold-gym/releases/tag/v0.2.0-rc.1) 不含本次新增内容。完整评测使用固定版本的 Node.js 裁判。无需 GPU 或预训练权重，本仓库不附带商业游戏原画、真人录像或已训练模型。

## Open 32 首发基线

每条策略使用同一组 32 个公开种子，轮换四个座位。下表 96 局均已从动作记录独立复放，共 7,385 步。点击策略名可下载原始 JSONL。

| 策略 | 个人终局存活 | 平均 Boss 伤害占比 | 团队通关 |
| :--- | ---: | ---: | ---: |
| [顺序落位](arena/web/results/scan.jsonl) | **11/32** · 34.38% | **4.75%** | 0/32 |
| [中线部署](arena/web/results/center.jsonl) | 10/32 · 31.25% | 3.74% | **2/32** |
| [Tiny PPO · 单次更新](arena/web/results/tiny.jsonl) | 2/32 · 6.25% | 0.00% | **2/32** |

**存活、贡献和通关是三个问题。** 例如种子 `2061216030`，中线部署的受测席位被淘汰，队友仍然通关。两条规则策略只有 1 局的存活数差距，逐局比较却有 7 个不同结果。[查看逐局对比和置信区间](https://stronghold-gym.orange-plum-1707.chatgpt.site/#ranking)。

Boss 占比对所有局取均值，淘汰、未到首领战或全队伤害为零的局记 0。Tiny PPO 只训练了一局，用于演示训练流程。公开小样本无法证明对未见局面的泛化，也不代表实机胜率。

## 快速开始

准备 Git、Node.js 22 或更高版本和 [uv](https://docs.astral.sh/uv/)。以下是 CPU 路线。使用递归克隆，GitHub 自动生成的源码压缩包不含规则子模块。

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

### 写策略并参赛

在 [arena/agent.py](arena/agent.py) 修改 `act(obs)`，返回三个整数 `(primary, slot, direction)`。默认示例使用中线部署。每次运行选择新的输出文件。

```sh
uv run --no-sync python arena/panel.py --policy custom --smoke --out runs/smoke.jsonl
uv run --no-sync python arena/panel.py --policy custom --out runs/open32.jsonl
uv run --no-sync python arena/verify.py runs/open32.jsonl
```

在[榜单的「本地对比」](https://stronghold-gym.orange-plum-1707.chatgpt.site/#ranking)选择 `open32.jsonl` 预览结果，文件留在浏览器里。正式提交请按[协议](arena/README.md)提供方法说明、版本与记录，维护者复验后更新榜单。

### 训练一局并复放

示例从随机初始化的 Tiny 策略开始，单席对战三名 Bot，做一次 PPO 更新。在空的输出目录上运行。训练完成后可在 `runs/preview-cpu/` 中查看 `latest.pt`、`metrics.jsonl` 和完整动作记录。

```sh
uv run --no-sync python -m ash_rl.competitive_ppo --run-dir runs/preview-cpu --model tiny_1m --device cpu --seed 752001 --learner-seats 1 --opponent bot --games-per-update 1 --epochs 1 --minibatch 64 --max-updates 1 --save-replays
uv run --no-sync python scripts/replay_competitive.py runs/preview-cpu/replays-1.jsonl
```

复放器核对动作合法性、四席结算和终局。成功时显示 `Verified 1 complete exact matches`。该例用于验证安装和训练流程。策略强弱请用独立种子评测，参见[小规模对照结果](research/v7/LEARNING.md)。

## 研究与开发

- **裁判和加速**　完整对局按 [Stronghold-Protocol 固定提交](https://github.com/PINKCONCRETE/Stronghold-Protocol/tree/f25db97670dc3562e12d36600449f99dc8d8e020) 结算。原生模拟覆盖部分已验证场景。使用 Rust 扩展时，安装支持 Rust 2024 的稳定工具链，执行 `uv run --no-sync python scripts/v7/install_native.py`。详见[构建与复验](research/v7/RUNBOOK.md)。
- **训练记录**　此前的[单席 BC 与 PPO 对照](research/v7/LEARNING.md)使用另一组 64 局协议，留出集存活从 23/64 变为 16/64，结论为 `HOLD`。两套评测分别报告。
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

- 多批完整对局、断点续训和配对评测见[训练指南](docs/SERVER-TRAINING-GUIDE.md)。
- 常规 Gym 基线可用 `uv run --no-sync ash-bench --help` 和 `uv run --no-sync ash-train --help` 查看。历史多卡训练例子见[B20Z 指南](docs/b20z_training_guide.md)。
- 研究文档的历史命令与公开测试样例范围见[复验材料说明](research/README.md)。

### 导入本地真人对局

在相邻的 `stronghold-dev-play` 开局后，服务端会把每局写到 `../human_replays/`。打完后在 gym 根目录运行，`--out` 指定本次新建的数据目录。

```powershell
.\.venv\Scripts\ash-human-import --inputs ..\human_replays --out ".\runs\human-$(Get-Date -Format yyyyMMdd_HHmmss)"
```

`bc/` 可以直接交给 `ash-v4-bc`，`surrogate/` 可以直接交给 `ash-surrogate-train`。每条样本的 `rows.jsonl` 都能定位到原局的玩家和动作序号或战斗 ID。`matches.jsonl` 保留对局配置、结果和按座位计算的终局回报。转换器检查三阶段动作与观测中的掩码，并统计 v4 无法表达的原始操作。

中断或弃局仍能提供已结算的战斗样本；可编码的人类动作放在 `actor_only/`，供不训练价值头的模仿学习使用。保留原始 JSONL，待重连结算后可以重新转换。

</details>

## 致谢与来源

- [sganggs/Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol) 及贡献者提供核心规则引擎、战斗模拟、内置 Bot 和数据工具。项目通过固定子模块使用这套裁判。
- [Stardust-minus/Stronghold-RL](https://github.com/Stardust-minus/Stronghold-RL) 启发了 Node 与 Python 的通信、实体建模与布阵打分。
- [Kengxxiao/ArknightsGameData](https://github.com/Kengxxiao/ArknightsGameData)、[ArknightsAssets/ArknightsGamedata](https://github.com/ArknightsAssets/ArknightsGamedata)、PRTS Wiki、黑蓑影卫攻略组和社区实测贡献者为版本更新和机制核对提供参考。
- [arknights-stronghold-ai](https://github.com/bluenight258/arknights-stronghold-ai) 提供了同方向的研究参考。[RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) 启发了单项任务展示与提交协议。本榜使用本项目生成的离线对局记录。

## 参考项目、版本升级与机制审计

- 全部外部开源参考、许可协议与洁净室红线见 [REFERENCES.md](REFERENCES.md) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- 机制还原度与差异审计见 [docs/mechanics_diff_audit.md](docs/mechanics_diff_audit.md)。
- 新赛季 / 新序列升级与数据编译流程见 [docs/version_update_workflow.md](docs/version_update_workflow.md)。

## 许可与说明

项目源码采用 [GPL-3.0-or-later](LICENSE)。本项目为非官方同人研究项目，与上海鹰角网络科技有限公司及发行方无关联。游戏名称、设定、文本、美术和相关数据的权利归各自权利人所有。更多信息见 [第三方声明](THIRD_PARTY_NOTICES.md)。
