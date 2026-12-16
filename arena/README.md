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

3. 在[四人协作](https://stronghold-gym.orange-plum-1707.chatgpt.site/#ranking)使用「导入本地记录」查看预览。文件不会上传。正式参赛请[提交 Issue](https://github.com/PINKCONCRETE/stronghold-gym/issues/new?template=benchmark.yml)，附可复现的方法、版本、硬件、预算、额外数据说明和公开 JSONL 链接。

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
- 可将 `custom` 换成 `scan` 或 `center` 跑通示例。团队胜负为主指标，同值并列。初始发布包不含任何队伍的参赛成绩。

## 五个观察角度

网页预留五个赛道。当前开放 Open 32 四席协作提交，其余赛道按各自的规则单独评测，不从一份四席记录推算全部排名。

| 赛道 | 指标与条件 |
| --- | --- |
| 四人协作 | 完整对局的团队胜负。同时报告四席到场及全员存活通关情况 |
| 单人挑战 | 按规则版本、难度、主 Boss 与隐藏关分别统计 |
| 播报榜 | 四种策略同场轮换 64 局，各坐每个位置 16 次。按个人 Boss DPS 排序，另列团队击杀用时与击杀率 |
| 击杀效率 | 同时报击杀率及成功击杀局的战斗时间中位数，单独标明模拟倍率 |
| 叠层 | 主 Boss 开战时存活席位的生效羁绊层数之和。报告到场率及到场局的中位数、最高值，缺失单列 |

### 播报榜口径

主 Boss 阶段，个人 DPS 取逐局本席 Boss 伤害除以该场战斗秒数，再对有记录的场次求平均，含未击杀局。团队速杀看成功击杀用时的中位数，越短越好，同时列出全部开局的击杀率。缺少计时或时间为零时不计算 DPS 和用时，无有效样本显示「—」。同一场的击杀用时属于全队，隐秘核心另计。

本地导入 Open 32 后可切换到播报榜查看四个席位各自的秒伤和有效样本数。该预览按固定席位显示，不参加正式轮换组排名。

## 单步挑战

固定同一份状态，只替换一个动作。网页包含 6 个原地转向、3 个升本决策、5 个联防选择与 8 个场上装备目标。完整合法动作以裁判为准。单题不计入整局排名。

```sh
uv run --no-sync ash-stronghold-bench
uv run --no-sync ash-stronghold-bench --puzzle facing --action 48 10 3
uv run --no-sync ash-stronghold-bench --puzzle facing --action 48 10 1
uv run --no-sync ash-stronghold-bench --puzzle r14_equip --action 36 17 0
```

维护者用 `uv run --no-sync python arena/render.py` 重新计算 22 个单步选项，生成空榜与练习数据文件 `web/board.js`。

## English

**Stronghold Gym** is an offline research environment for strategy learning. [Install](../docs/START.md) the CPU environment, implement `act(obs)` in [agent.py](agent.py), then run the three commands at the top of this page. The Open 32 protocol evaluates an entire four-seat team. Each seat has an independent visible observation and memory. Return three integers for the primary action, slot and direction.

[Submit](https://github.com/PINKCONCRETE/stronghold-gym/issues/new?template=benchmark.yml) a reproducible method, version, data and compute disclosures, and 32 complete JSONL records. Independent action replay checks the outcome. The initial board ships without participant results. The web lab contains precomputed examples. Run the full referee locally.
