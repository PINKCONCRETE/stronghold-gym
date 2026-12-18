# Stronghold Gym · 接入自己的 AI

单人规程 20、四席终极模拟都能通过 Gymnasium 运行。策略读当前席位的观测，选一个合法动作。环境推进到下一次决策，最后返回团队结算。

## 安装和试跑

准备 Git、Node.js 22.15 或更新版本、Python 3.11 和 uv。仓库使用两个固定的上游子模块。首次克隆时加上 `--recurse-submodules`，已有仓库执行以下命令。

```sh
git submodule update --init --recursive
uv sync --locked --python 3.11 --extra sim
uv run --no-sync python examples/gym_agent.py
uv run --no-sync python examples/gym_agent.py --scenario alliance --seats 0 1 2 3
```

这两个例子只需 CPU。训练或加载 PyTorch 权重时，按[完整安装指南](START.md)添加训练依赖。

## 接入策略

```python
import gymnasium as gym
from ash_sim.ai_check import baseline

with gym.make("ash_sim:Stronghold-v0", scenario="solo") as env:
    obs, info = env.reset(seed=57)
    while True:
        action = baseline(obs)
        obs, reward, done, truncated, info = env.step(action)
        if not info["exec_ok"] or truncated:
            raise RuntimeError(info)
        if done:
            print(info["round"], info["victory"], info["team_boss_damage"])
            break
```

把 `baseline(obs)` 换成自己的函数就能跑。先试随机策略时可用 `env.action_space.sample(mask=obs["action_mask"])`。完整示例见 [gym_agent.py](../examples/gym_agent.py)。

| 要跑的比赛 | 构造参数 |
| --- | --- |
| 单人规程 20 | `scenario="solo"` |
| 智能体控制一席，其余三席由规则 Bot 控制 | `scenario="alliance"` |
| 四席由自己的策略依次决策 | `scenario="alliance", controlled_seats=(0, 1, 2, 3)` |
| 在单个进程中顺序计算战场 | `field_threads=0` |
| 让同一局的独立普通战场并行 | `field_threads=2` 或 `4`，含主执行线程 |

四席默认使用 2 个战场线程，单人默认串行。联防和共享 Boss 按原裁判顺序推进。并发采集多局时可为各局分别创建环境，先用 `field_threads=0`，再根据可用核心数选择并行度。连续跑局请复用环境，`reset` 会复用已加载裁判的 Node 进程。

### 观测和动作

- `obs["active_seat"][0]` 表示当前行动席。多席共享权重时，按席位分别保存记忆。策略只读取 `obs`，`info` 用于记分和调试。
- `obs["action_mask"]` 是长度 2,787 的 `int8` 数组。值为 1 的动作可以提交。`env.unwrapped.action_masks()` 返回布尔掩码。终局掩码全零。
- `from ash_sim import encode_action, decode_action` 可在整数和 `(primary, slot, direction)` 之间无损转换。部署目标格为 0 至 35，方向 0 至 3 依次为右、上、下、左。装备目标是 0 至 17 的单位槽。无参数的动作把后两项填零。
- 已有多动作头模型可直接使用 `primary_mask`、`place_tile_mask` 和 `equip_target_mask`。[完整字段布局](../src/ash_core/tactical_schema.py)与训练时的 20,303 字节观测对应。
- 合法整数范围内的屏蔽动作返回 `exec_error="MASKED_ACTION"` 和零奖励，保留当前局面与操作预算。改选合法动作后可继续。上游拒绝请求时检查 `info["exec_error"]`，例如隐藏库存耗尽。越界动作会抛出异常。
- `reward` 归属于刚行动的 `info["acting_seat"]`，返回的下一份观测属于 `active_seat`。终局用 `info["victory"]` 统计通关，用 `team_boss_damage` 统计全队伤害。
- 每席每轮最多 28 步准备操作，同一单位每轮最多移动 2 次。准备时领奖先核对容量和费用。站位、朝向和装备留给策略。
- 「追随者们」或「投机骰子」触发换指令后，`choice_tokens[i, 6] == 1` 标出候选，`choice_ids[i]` 编码对应指令。用 `encode_action(64 + i)` 提交第 `i` 项，下标从 0 开始。选完才可准备，达到 28 步上限后仍可选择。连续触发时每次读取最新观测。
- 默认开启主动指令宏，目标由上游选择器给出，`command_actions=False` 可关闭。被动指令由裁判自动结算。第一季四席榜保留既有的动作和观测口径，提交时使用 [Arena 入口](../arena/README.md)。

## 高保真模拟

Gym 直接运行 [sganggs 的 Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol)。经营阶段共享卡池，战斗按原有顺序推进部署、移动、攻击、技能、状态效果、漏怪和联防。Boss 保留共享血池与各席的伤害归属。快版跳过无观众的画面事件，合并逐帧函数调用，并在安全时省略快照复制和冷却中的攻击参数计算。

| 模式 | 默认裁判 | R13 敌人生命倍率 | R14 敌人生命倍率 |
| --- | --- | ---: | ---: |
| 单人规程 20 | [ca1fe23d](https://github.com/PINKCONCRETE/Stronghold-Protocol/commit/ca1fe23db016241a3b4d79bbec52c14f433d9a8b) | 7.726234 | 8.885169 |
| 四席终极模拟 | [f25db976](https://github.com/PINKCONCRETE/Stronghold-Protocol/tree/f25db97670dc3562e12d36600449f99dc8d8e020) | 9.011879 | 10.363661 |

表中倍率适用于该轮受倍率影响的敌人。Boss 共享血池单独结算。单人裁判沿用 RC3 的 [8772b8fc](https://github.com/sganggs/Stronghold-Protocol/commit/8772b8fc778f38d7cbeb5e588c0f8bd5d81d22d4) 倍率表，自动测试逐轮读取比赛中的 15 组倍率。寄生者、管乐家和造型仪的验证见[机制核对表](mechanics_diff_audit.md)。已检出的仓库请执行 `git submodule sync --recursive` 和 `git submodule update --init --recursive`。

源码安装会自动定位两个子模块。使用 wheel 时，分别设置 `ASH_PROTOCOL_ROOT` 和 `ASH_SOLO_PROTOCOL_ROOT` 指向相应的上游工作目录。加载时核验规则与数据的 SHA-256。复放历史单人实验时，通过 `protocol_root` 指定原来的干净目录。RC3 对应 `8772b8fc`，旧版默认裁判对应 `f25db976`。四席第一季仍锁定 `f25db976`。第一次 `reset` 后，`env.unwrapped.runtime_info` 提供裁判版本、数据指纹、加速模块与线程配置。

## 一致性复验

```sh
uv run --no-sync ash-gym-check --scenario solo --games 2
uv run --no-sync ash-gym-check --scenario alliance --seats 0 1 2 3 --start 57 --games 4 --field-threads 4 --repeats 3
uv run --no-sync ash-gym-check --scenario alliance --seats 0 1 2 3 --start 40001 --games 100 --count-work
uv run --no-sync ash-stronghold-bench
```

`ash-gym-check` 用相同种子和固定策略分别跑 `reference` 与 `fast`。每次决策都核对观测、动作掩码、动作、奖励和结算信息，并比较裁判状态摘要。摘要覆盖各席状态、卡池、调度队列和 6 条随机流。发现差异会报出种子、决策步和字段类别。计数和计时分开执行。

四席榜的旧记录按原协议逐步重放。每个文件只接受同一组已知规则与编码指纹，并核对完整动作、阶段记录和终局。[第一季复验说明](../arena/README.md)

## 实测数据

### 单核战斗

在一颗固定逻辑 CPU 上，从相同的战场初值开始运行到结算。每个对照都包含构造和战斗推进。Rust 使用通用 release 构建的 `NativeFieldPool(1).resolve_raw`。所有场次核对终止 tick、随机数状态和完整结算。

| 场景 | 原版 Node，tick/s | 关闭画面事件，tick/s | Gym 快版 Node，tick/s | Gym Rust，tick/s | Rust 相对原版 |
| --- | ---: | ---: | ---: | ---: | ---: |
| R1，12 场，18,768 tick | 224,035 | 229,997 | 235,180 | 650,386 | **2.90×** |
| R13，4 场，25,842 tick | 14,657 | 15,283 | 15,999 | 73,045 | **4.98×** |

单独计时上游 `Battle.step()` 循环和相同频率的事件清空，R13 原版为 14,686 tick/s，Gym 快版 Node 为 16,045 tick/s。Rust 从原始参数整场运行，表中使用相同的建场至结算口径。R13 含个人战场、联防、替换种子与替换阵容。4 场均逐帧核对了 Rust 状态摘要。[原生战场支持范围](../research/v7/COVERAGE.md)

### 整局运行

同一颗逻辑 CPU，战场串行，四席都由示例策略控制。种子 40001 至 40100，从 R1 打到自然终局，结束于 R6 至 R11。计时包含重置、Python 策略、进程通信、观测校验和终局读回，预热单独记录。

| 指标 | 原版裁判 | Gym 快版 Node |
| --- | ---: | ---: |
| 100 局总用时 | 180.74 秒 | **136.33 秒** |
| 非强制决策/秒 | 79.84 | **105.84** |
| 进程累计 CPU 时间 | 172.20 秒 | 129.47 秒 |
| 决策数 | 14,430 | 14,430 |
| 战斗步数 | 6,113,451 | 6,113,451 |
| 临时数组复制的状态与监听器条目 | 101,458,342 | 24,182,060 |
| 攻击参数计算次数 | 34,539,741 | 23,698,076 |

单核整局吞吐 **1.33×**。同样的战斗步数，临时复制减少 **76.2%**，攻击参数计算减少 **31.4%**。两边都更新敌人 29,952,228 次、执行我方攻击 263,018 次。

独立的并行样本使用种子 57 至 60。四席示例策略启用 4 个战场线程，4 局耗时中位数从 6.22 秒降到 2.70 秒，吞吐 **2.30×**。一席示例策略加三名 Bot，启用 2 个战场线程，4 局从 35.23 秒降到 19.21 秒，吞吐 **1.83×**，其中 3 局进入 R14。

### 测试条件与复现

Windows、i7-13650HX、Node.js 26.13.1，四席使用 `f25db976`。战场基准预热 3 轮，轮换执行顺序，取 12 轮耗时中位数。单核整局每组预热 1 局，正式计时 100 局。并行样本分别交错计时 3 轮和 2 轮。[原始读数与校验摘要](benchmarks/rc3.json)

```sh
uv run --no-sync --with psutil python scripts/bench_ai_budget.py --cpus 2 --games 100
uv run --no-sync python scripts/v7/install_native.py
uv run --no-sync --with psutil python scripts/bench_ai_ticks.py --cpu 2 --rust
```

将 CPU 编号 2 换成本机可用的逻辑 CPU。Rust 构建需要支持 2024 edition 的工具链。只对照三种 Node 路径时可以跳过构建并去掉 `--rust`。
