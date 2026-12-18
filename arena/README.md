# Stronghold Bench

[公开榜单](https://stronghold-gym.orange-plum-1707.chatgpt.site/) · [提交正式组](https://github.com/PINKCONCRETE/stronghold-gym/issues/new?template=benchmark.yml) · [安装环境](../docs/START.md) · [English](#english)

## 四席评测

四个席位各自调用 [agent.py](agent.py) 中的 `act(obs)`，只读取本席可见信息。可以共享权重，各席的记忆独立。每局开始时可以用 `reset()` 初始化策略。函数返回 `(primary, slot, direction)` 三个整数。

按[安装指南](../docs/START.md)配置环境，在仓库根目录运行。命令默认使用 `Open 32`，加 `--panel official` 选择第一季正式组。`--verify` 从记录中读取组别，逐步重放，无需加载策略。每次运行选一个新文件名。

```sh
# 试跑一局
uv run --no-sync python arena/team.py --policy custom --smoke --out runs/smoke.jsonl

# 快测
uv run --no-sync python arena/team.py --policy custom --out runs/open32.jsonl
uv run --no-sync python arena/team.py --verify runs/open32.jsonl

# 正式组
uv run --no-sync python arena/team.py --policy custom --panel official --out runs/s01.jsonl
uv run --no-sync python arena/team.py --verify runs/s01.jsonl
```

[导入记录](https://stronghold-gym.orange-plum-1707.chatgpt.site/#ranking)可在浏览器里预览。两组结果单独存放。正式参赛请[提交 Issue](https://github.com/PINKCONCRETE/stronghold-gym/issues/new?template=benchmark.yml)，附上 256 局的完整记录、代码版本、策略说明、硬件和推理预算。

| 字段 | 说明 |
| --- | --- |
| `primary` | 0 至 127。按 `primary_mask` 选择合法动作，包括强制选择事件 |
| `slot` | 部署时取 4 × 9 面板中的 0 至 35 号格，装备时选 0 至 17 号携带者。使用对应的 `place_tile_mask` 或 `equip_target_mask` |
| `direction` | 0 右、1 上、2 下、3 左。不需要的参数可填 0 |

[观测编码](../src/ash_core/tactical_schema.py) · [示例规则](panel.py) · [评测入口](team.py) · [阶段记录](observe.mjs)

### 裁判与兼容性

四席默认运行加速版。用 `--runtime reference` 复验同一份记录可直接对照原版。新对局会显示本席换指令的候选，用 `(64 + i, 0, 0)` 选择第 `i` 项，下标从 0 开始。第一季的领奖编码保持不变。

两组均可复验 RC2 和 RC3 的完整记录。复验器根据规则与编码指纹恢复历史版本的换指令行为，每份文件只能使用同一对指纹。

单人规程 20 使用 [ca1fe23d](https://github.com/PINKCONCRETE/Stronghold-Protocol/commit/ca1fe23db016241a3b4d79bbec52c14f433d9a8b)，沿用 [8772b8fc](https://github.com/sganggs/Stronghold-Protocol/commit/8772b8fc778f38d7cbeb5e588c0f8bd5d81d22d4) 的单人敌人倍率。[接入与实测](../docs/ai-gym.md)

### 开局与复验

| 分组 | 协议 | 种子 | JSONL 上限 |
| --- | --- | --- | --- |
| Open 32 · 快测 | `open32-team-v1` | 2061216000 至 2061216031 | 16 MiB |
| Frozen 256 · 第一季 | `frozen256-team-s01-v1` | [本季清单](frozen256.json) | 128 MiB |

正式组用系统随机源从 1 至 2³¹−1 等概率无放回抽取，排除快测种子，升序存档。所有参赛策略使用同一份公开清单。[校验代码](suites.py)固定了种子列表的 SHA-256。每个种子只跑一次，提交时保留所有对局。公开种子用于同组比较，调参次数请在提交时披露。

- 四席均由被测策略控制，从第 1 回合打到自然终局。裁判为 [Stronghold-Protocol f25db976](https://github.com/PINKCONCRETE/Stronghold-Protocol/tree/f25db97670dc3562e12d36600449f99dc8d8e020)，`act3autochess@V3_1_1`，`ultimate / alliance`。
- 允许使用本席观测和本局历史。禁止读取隐藏信息、共享私有观测、跨局更新、按种子或局序查表、挑局拼接和改变裁判。披露训练数据、规则与搜索辅助、算力、利益关联。
- 使用 UTF-8 JSONL，每行一局，最多 1 MiB、16,384 步。每步保存 `[seat, primary, slot, direction]`。复验核对版本、动作掩码、顺序、阶段记录与终局。维护者复验并审核说明后更新榜单。
- 团队按通关率排序，同值并列。快测用于开发。单人挑战按难度与裁判版本另分组。

### 榜单指标

| 赛道 | 统计方法 |
| --- | --- |
| 四人协作 | 团队通关率、四席进入主 Boss 的比例、通关且全员存活的比例 |
| 单人挑战 | 按难度分组统计主 Boss、隐秘核心与主战到场率 |
| 播报榜 | 主 Boss 阶段个人 DPS、团队击杀用时、团队击杀率 |
| 击杀效率 | 主战击杀率，主战与隐秘核心各自的击杀用时中位数 |
| 叠层榜 | 全队总层数或单个盟约的中位层数、最高层数和主战到场率 |

**播报榜** 用主 Boss 阶段的 `bossEnd.damage[seat]` 除以 `bossEnd.seconds`，再对有效场次取平均，含未击杀局。团队用时取成功击杀局的战斗秒数中位数，四席共享。零时长或缺失计时的场次跳过 DPS 和用时统计。团队击杀率的分母是全部开局。

**叠层榜** 在主 Boss 开战时记录存活席位的生效羁绊。`boss.byBond` 按席位保存每个羁绊的层数，逐席之和与 `active` 一致，全队合计与裁判解锁隐秘核心时使用的 `gate` 一致。页面可选择总层数、10 个核心盟约或 16 个其他羁绊。某盟约未激活时记 0。中位数和最高值只计到场局，旧版 Open 32 缺少明细时仅使用总数。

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

Stronghold Gym is an offline research environment for four-seat strategy learning. [Install](../docs/START.md) the CPU environment and implement `act(obs)` in [agent.py](agent.py). Each seat observes its own state and returns three integers for the action, target and direction.

Use the 32 fixed starts for development. For an official submission, run `--panel official` on the [256 published seeds](frozen256.json) drawn once for season one. Replay the JSONL file with `--verify` and [submit](https://github.com/PINKCONCRETE/stronghold-gym/issues/new?template=benchmark.yml) the complete record, method and compute details. The browser includes four precomputed decision exercises.
