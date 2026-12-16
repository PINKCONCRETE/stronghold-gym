# Stronghold Bench

[公开榜单](https://stronghold-gym.orange-plum-1707.chatgpt.site/) · [四席提交](https://github.com/PINKCONCRETE/stronghold-gym/issues/new?template=benchmark.yml) · [安装环境](../docs/START.md) · [English](#english)

## Open 32 四席挑战

让自己的策略同时控制整支队伍。每席通过独立的 `act(obs)` 获取本席的可见战术观测。四席可以使用同一套权重，记忆和决策相互独立。

1. 按[安装指南](../docs/START.md)准备环境。在 [agent.py](agent.py) 实现 `act(obs)`，按需提供 `reset()`。返回 `(primary, slot, direction)` 三个整数。
2. 在仓库根目录运行下列命令。第一条只跑一局，第二条跑全套，每次换一个新文件名。第三条不加载策略，直接复验全部动作与结算。

```sh
uv run --no-sync python arena/team.py --policy custom --smoke --out runs/smoke.jsonl
uv run --no-sync python arena/team.py --policy custom --out runs/open32.jsonl
uv run --no-sync python arena/team.py --verify runs/open32.jsonl
```

3. 在[四人协作](https://stronghold-gym.orange-plum-1707.chatgpt.site/#ranking)选择 Open 32 组，使用「本地对比」查看结果。文件不会上传。正式参赛请[提交 Issue](https://github.com/PINKCONCRETE/stronghold-gym/issues/new?template=benchmark.yml)，附可复现的方法、版本、硬件、预算、额外数据说明和公开 JSONL 链接。

| 字段 | 说明 |
| --- | --- |
| `primary` | 0 至 127。按 `primary_mask` 选择合法动作，包括强制选择事件 |
| `slot` | 部署时取 4 × 9 面板中的 0 至 35 号格，装备时选 0 至 17 号携带者。使用对应的 `place_tile_mask` 或 `equip_target_mask` |
| `direction` | 0 右、1 上、2 下、3 左。不需要的参数可填 0 |

[观测编码](../src/ash_core/tactical_schema.py) · [示例规则](panel.py) · [评测入口](team.py) · [阶段记录](observe.mjs)

### 固定条件

- 裁判为 [Stronghold-Protocol f25db976](https://github.com/PINKCONCRETE/Stronghold-Protocol/tree/f25db97670dc3562e12d36600449f99dc8d8e020)，`act3autochess@V3_1_1`，`ultimate / alliance`，四席均由被测策略控制。从第 1 回合开始，完整结算。
- 公开种子 `2061216000` 至 `2061216031`，每局恰好一次。策略只能读自身可见观测与本局历史，禁止读取隐藏信息、跨席共享私有观测、按种子或局序查表、跨局更新、挑局拼接或改变裁判。披露训练集、公开面板调参次数、规则与搜索辅助、推理资源和利益关联。
- JSONL 文件使用 UTF-8，最多 16 MiB，32 行，每行最多 1 MiB。每步记录 `[seat, primary, slot, direction]`，每局最多 16,384 步。`phases` 保存各轮生效层数及首领战诊断，`seats` 和 `victory` 保存结算。
- 维护者在可信版本上读取记录文本，逐局验证动作顺序、掩码、版本、结算与阶段信息。审核说明后手动更新榜单。复放只能验证结果一致，不能单独证明未偷看隐藏信息。当前是公开开发集，尚无保密评测或统一推理预算。
- [顺序落位](web/results/team-scan.jsonl) 与 [中线部署](web/results/team-center.jsonl) 为流程示例。在上面第二条命令将 `custom` 改成 `scan` 或 `center` 即可重新生成。团队胜负为主指标，同值并列。

## 分组与指标

各组独立报告。网页可下载历史面板的逐局数值摘要。历史记录未随附策略权重和完整动作，不授予 Open 32 的逐步复验资格。

| 数据 | 范围 | 用途 |
| --- | --- | --- |
| [四席研究组](web/archive/team64.json) | ABYSS，1896432000–1896432063，5 套完整编队 | 原生规则开关预演、混编队、纯网络与规则辅助对照。使用原始实验清单校验每局 SHA-256。策略的观察权限和推理成本有差异 |
| [单人模型适配](web/archive/solo64.json) | 单人 20 难，1908920000–1908920063 | [bluenight258 v8](https://github.com/bluenight258/arknights-stronghold-ai/releases/tag/v8.0-2.8.01) 单人模型的跨环境适配与本地对照。固定领袖、动作拆分、默认朝向、观测编码、辅助和旧版敌人倍率会影响结果。只评价当前适配方案 |
| [AlphaArk 作者指定版](web/archive/alpha-dev.json) | 单人规程 20，1975275000–1975275099 | 本项目复测 [AlphaArk v0.3.0](https://github.com/Archettto/alpha-ark/releases/tag/v0.3.0) 完整模型。模型提交 `393a6cae`，指定裁判 `8772b8fc`，由模型选核心，自动售卖关闭 |

**协作**按完整比赛胜负计分。四席到场要求四人都进入主 Boss，全员通关还要求全部保留存活标记。

**播报**只比较同局上场且轮换均衡的四种策略，各在每个座位出现 16 次。每局用个人结算伤害除以团队伤害，分母为零则占比为 0，之后对全部开局取均值。独占第一要求至少两席有输出且本人严格最高。历史团队伤害可能含后续阶段。

**击杀效率**只对有战斗计时的成功击杀局报告中位数，同时展示总击杀率。AlphaArk 记录取评测器的 `sec`，即战斗时钟除以模拟倍率。不要与单局运行的墙钟时间混用。

**叠层**取主 Boss 开战时存活席位的生效羁绊层数之和。中位数和最高值只计到场局，同时列出到场率。无记录用缺失值表示。

## 单步挑战

固定同一份状态，只替换一个动作。网页包含 6 个原地转向、3 个升本决策、5 个联防选择与 8 个场上装备目标。完整合法动作以裁判为准。单题不计入整局排名。

```sh
uv run --no-sync ash-stronghold-bench
uv run --no-sync ash-stronghold-bench --puzzle facing --action 48 10 3
uv run --no-sync ash-stronghold-bench --puzzle facing --action 48 10 1
uv run --no-sync ash-stronghold-bench --puzzle r14_equip --action 36 17 0
```

维护者用 `uv run --no-sync python arena/render.py` 复放公开四席记录、重算 22 个单步选项并读取已审核的历史数值，生成 `web/board.js`。

## English

**Stronghold Gym** is an offline research environment for strategy learning. [Install](../docs/START.md) the CPU environment, implement `act(obs)` in [agent.py](agent.py), then run the three commands at the top of this page. The Open 32 protocol evaluates an entire four-seat team. Each seat has an independent visible observation and memory. Return three integers for the primary action, slot and direction.

[Submit](https://github.com/PINKCONCRETE/stronghold-gym/issues/new?template=benchmark.yml) a reproducible method, version, data and compute disclosures, and 32 complete JSONL records. Independent action replay checks the outcome. Historical tests are separate by referee, task and information access. They do not estimate live-game or held-out performance.
