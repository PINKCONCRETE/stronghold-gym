# stronghold-gym

面向《明日方舟》**《卫戍协议：规程》——终极模拟（最高难度）与同盟模拟（1–4 人联机协作）**的数据驱动版本更新管线、独立无头高保真仿真环境与多智能体强化学习（RL）研究框架。

> **免责与版权声明**：本项目采用 **GNU GPL-3.0-or-later** 协议开源，仅限非商业同人学习与强化学习研究，与上海鹰角网络科技有限公司（Hypergryph）及各区发行方无任何关联。《明日方舟》的游戏名称、数值表、文本与美术版权归原版权方所有。本仓库不分发任何官方原始解包数据或美术图片，相关数据需用户通过 `ash-data` 管线在本机按需同步。

## 与 `arknights-harness` 的分工

本项目与真机接入层仓库 `arknights-harness`（Apache-2.0）分离维护：

- **`stronghold-gym`（本仓库，GPL-3.0-or-later）**：负责从官方数据结构编译版本无关 IR、驱动无头确定性仿真环境（支持常规 30 帧 / Boss 阶段 20 帧配置、索敌仇恨、卡池/波次/机变生成逻辑、终极模拟 115% 移速与同盟模拟联防/血量合并），并在多卡 GPU（如 4× B20Z）或云服务器上执行大规模 RL 训练。
- **`arknights-harness`（配套仓库，Apache-2.0）**：负责 MuMu 模拟器 12 + ADB 真机控制、70s/30s/16s 硬实时倒计时守卫、增量视觉感知与实机战报回流。

## 四层单向架构

1. `ash_core`：Pydantic v2 状态/动作/配置契约与 `ParitySample` 定义（零内部依赖）。
2. `ash_data`：版本更新数据管线（本地拉取 `ArknightsGameData` → 编译标准 IR → 版本 Diff 审计与 `NEEDS_HANDLER` 未覆盖机制扫描）。
3. `ash_sim`：独立仿真与 RL 环境层（抽象 `SimBackend` 接口，首期对接剥离 UI 后的 `Stronghold-Protocol` 无头确定性内核；内置 30 帧 / Boss 20 帧步长调度、索敌仇恨引擎与 `PettingZoo`/`Gymnasium` 接口）。
4. `ash_rl`：策略基线、Masked PPO + Entity Transformer + Placement Picker、混合队友池训练、硬件算力预检（`ash-check-compute`）与 Sim-to-Real 战报比对器（`parity.py`）。

## 快速开始

```bash
# 安装核心与开发检查工具（无头 Linux 训练机与 Windows 本机通用）
uv sync --extra sim --extra data --extra dev

# 如需 PyTorch 训练环境
uv sync --extra sim --extra data --extra rl --extra dev

# 检查本机 / 训练机算力（CPU/RAM、Node.js、RTX 4060 或 4x B20Z CUDA 兼容性）
uv run ash-check-compute

# 运行代码审查门禁与全部单测
uv run ruff check src tests
uv run mypy src tests
uv run pytest
```

## 参考项目与机制审计

- 全部外部开源参考、许可协议与洁净室红线见 [REFERENCES.md](REFERENCES.md) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- 对照 PRTS Wiki 与黑蓑影卫攻略组的机制核对清单见 [docs/mechanics_diff_audit.md](docs/mechanics_diff_audit.md)。
