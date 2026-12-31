# 开源参考与资料来源登记簿（References & Compliance Ledger）

本项目采用 **GNU GPL-3.0-or-later** 协议。任何新增的外部代码依赖、仿真内核接入、算法借鉴或社区机制考据，均须在对应 PR 中同步更新本文件与 `THIRD_PARTY_NOTICES.md`。

## 1. GPL-3.0 兼容仿真与 RL 上游项目

| 项目 | 仓库地址 | 许可证 | 角色与使用边界 |
| :--- | :--- | :--- | :--- |
| Stronghold-Protocol | https://github.com/sganggs/Stronghold-Protocol | GPL-3.0-or-later | 首期高保真无头确定性仿真内核（`server/sim/`）与数据构建脚本参考；接入时保留原作者版权与 GPL-3.0 声明 |
| Stronghold-RL | https://github.com/Stardust-minus/Stronghold-RL | GPL-3.0-or-later | 参考其 Node↔Python IPC worker 桥接、Entity Transformer（`model5`）与空间布阵打分器（`picker_train5j`）思路 |

四席赛季使用 [f25db976](https://github.com/sganggs/Stronghold-Protocol/tree/f25db97670dc3562e12d36600449f99dc8d8e020)。[预览版本](crates/ash-sim/rules/preview.rev)用于独立的规则审查和准备阶段对照，详见[验收步骤](docs/native-workflow.md)。

## 2. 宽松协议直接依赖与配套项目

| 项目 | 仓库地址 | 许可证 | 用途 |
| :--- | :--- | :--- | :--- |
| arknights-harness | 配套独立仓库（本地同级目录） | Apache-2.0 | 真机 MuMu 12 / ADB 接入层，通过统一 JSON/Pydantic 契约交互 |
| Gymnasium | https://github.com/Farama-Foundation/Gymnasium | MIT | 单视角标准 RL 环境接口 |
| PettingZoo | https://github.com/Farama-Foundation/PettingZoo | MIT | 1–4 席位同盟模拟多智能体环境接口 |
| CleanRL | https://github.com/vwxyzjn/cleanrl | MIT | 单文件可读 Masked PPO 训练循环设计参考 |
| Pydantic | https://github.com/pydantic/pydantic | MIT | 跨模块状态、IR 与配置 Schema 强校验 |
| PyTorch | https://github.com/pytorch/pytorch | BSD-3-Clause | 策略网络与多卡 DDP 训练框架 |

Rust 原生环境使用 PyO3、Rayon、Serde 及可选的 mimalloc。库地址和许可见 [第三方说明](THIRD_PARTY_NOTICES.md)，实际版本见 [Cargo.lock](Cargo.lock)。

## 3. 游戏静态数据源与社区机制考据源

| 来源 | 地址 / 组织 | 版权说明 | 用途 |
| :--- | :--- | :--- | :--- |
| ArknightsGameData | https://github.com/Kengxxiao/ArknightsGameData / https://github.com/ArknightsAssets/ArknightsGamedata | 抓取脚本开源；游戏数值表版权属鹰角网络 | `ash_data` 本地拉取与编译输入源，**严禁将官方数据提交进本仓库** |
| PRTS Wiki | https://prts.wiki | 玩家共建百科（署名引用） | 终极模拟系数、115% 移速、同盟模拟 70s/30s/16s 计时、联防与血量合并规则核验 |
| 黑蓑影卫攻略组 | 社区公开攻略与机制考据 | 原作者所有（署名引用） | 卫戍协议高难终极模拟机制细节、版本热修与特殊交互核验 |
| PRTS 单人战斗规则 | [大君之赐](https://prts.wiki/w/大君之赐)、[残党乐团管乐家](https://prts.wiki/w/残党乐团管乐家)、[全自动造型仪](https://prts.wiki/w/全自动造型仪) | 玩家共建百科（署名引用） | [机制核对表 M-10 至 M-12](docs/mechanics_diff_audit.md) |

## 4. 严禁复制源码、权重或素材的隔离清单

| 项目 | 仓库地址 | 许可证现状 | 隔离原因 |
| :--- | :--- | :--- | :--- |
| MaaAssistantArknights (MAA) | https://github.com/MaaAssistantArknights/MaaAssistantArknights | AGPL-3.0 | AGPL-3.0 强网络传染条款，严禁复制代码 |
| GarrisonFarm | https://github.com/UnknownGlyph/GarrisonFarm | 无项目级 LICENSE | 默认保留所有权利，严禁复制代码或模型权重 |
| MaaAutoReverse | https://github.com/Ancientea/MaaAutoReverse | 无项目级 LICENSE | 默认保留所有权利，严禁复制代码 |
| ArknightsGameResource | https://github.com/yuanyan3060/ArknightsGameResource | AGPL-3.0 + 官方美术版权 | 官方美术资产禁止入库 |

## 5. 批量仿真、搜索与训练参考

AutoTavern、SpireNet、SpireAdvisor 的源码提交、论文、许可及与 ASH 的对应关系见[下一阶段调研](research/NEXT-STAGE-RESEARCH.md)。新战术搜索使用 Gym 的编码器与 Stronghold-Protocol 的战斗、动作及 Bot 接口。
