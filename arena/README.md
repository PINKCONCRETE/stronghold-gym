# Open 32 · Stronghold Gym 公开评测协议

[排行榜](https://stronghold-gym.orange-plum-1707.chatgpt.site/#ranking) · [单项挑战](https://stronghold-gym.orange-plum-1707.chatgpt.site/#lab) · [提交结果](https://github.com/PINKCONCRETE/stronghold-gym/issues/new?template=benchmark.yml) · [安装环境](../README.md#快速开始) · [English](#english)

评测对象是**只控制一个座位的完整策略**。另设四个固定局面的单步诊断。首轮是公开开发集，欢迎规则、学习、搜索以及混合策略参加。网页由静态文件构成，浏览器不会向服务器提交文件，也不会执行参赛代码。

## 1. 统一条件

| 项目 | Open 32 v1 |
|---|---|
| 版本 | `act3autochess@V3_1_1`，固定 [Node 裁判 f25db976](https://github.com/PINKCONCRETE/Stronghold-Protocol/tree/f25db97670dc3562e12d36600449f99dc8d8e020) |
| 模式 | `ultimate` / `alliance`，从第 1 回合到完整结算，14 回合配置 |
| 可见信息 | `visible`，受测策略只接收当前战术观测，可保存同一局内的记忆 |
| 队友 | 内置 `mixed` Bot 三席，固定引擎、种子及受测席位。队友仍然会响应局面变化 |
| 配置 | `meta_v3_1_1`，`diy=none`，关闭额外策略指令动作。详见 [evaluation_mode](../src/ash_rl/tactical_eval.py) |
| 种子 | 整数 `2061216000` 至 `2061216031`，共 32 局。受测座位为 `(seed - 2061216000) % 4`，从 0 编号 |
| 引擎 | `exact_engine=True`、`wait_full_match=True`，禁用近似结算，校验规则与观测编码指纹 |
| 产物 | UTF-8 JSONL，恰好 32 行，最多 4 MiB，每局最多 4,096 个决策 |

每席 8 局，每个种子仅绑定一个座位。网页按种子排序，座位显示为 1 至 4。更换规则、替换队友、四席自控、不同起始回合或附加信息的实验请分开报告。

## 2. 策略接口

只需修改本地 [agent.py](agent.py)。`act(obs)` 接收按名称索引的 NumPy 数组，返回整数三元组。需要维护记忆时可实现 `reset()`，每局开始前调用。具体输入见 [战术编码](../src/ash_core/tactical_schema.py)。

| 字段 | 含义 |
|---|---|
| `primary` | 0 至 127。先查看 `primary_mask`，强制选项出现时也要处理 |
| `slot` | 部署时为 4 × 9 面板中的 0 至 35 号格，装备时是 0 至 17 号携带者索引。使用对应的 `place_tile_mask` 或 `equip_target_mask` |
| `direction` | 0 右、1 上、2 下、3 左。动作不需要的参数可填 0 |

在仓库根目录运行。每次用新的输出文件，避免覆盖已有记录。首条命令只跑一局，不能上榜。

```sh
uv run --no-sync python arena/panel.py --policy custom --smoke --out runs/smoke.jsonl
uv run --no-sync python arena/panel.py --policy custom --out runs/open32.jsonl
uv run --no-sync python arena/verify.py runs/open32.jsonl
```

使用本仓库的模型时，也可以直接生成标准评测记录。只加载自己信任的本地权重。下例中的模型来自[训练示例](../README.md#训练一局并复放)。

```sh
uv run --no-sync python -m ash_rl.competitive_eval runs/preview-cpu/latest.pt --opponent bot --seed 2061216000 --games 32 --batch 2 --rotate-seats --reuse-workers --replays --device cpu --out runs/tiny-open32
uv run --no-sync python arena/verify.py runs/tiny-open32/candidate.jsonl
```

## 3. 计分

- **个人终局存活率**是主排序键。四席结算时读取受测席位的 `alive`，不能从团队胜负或个人剩余 LP 推断。网页允许按任一列降序，原始数值相同并列。
- **平均 Boss 伤害占比**按每局计算。存活、进入首领战且团队伤害大于零，取 `damage / total_damage`。其余记 0。最后除以全部 32 局。瓶颈可能在早期淘汰，也可能在首领战输出。
- **团队通关率**对四席整局的 `victory` 求平均。队友可以在你淘汰后通关。
- **统计边界**为 32 个公开样本。网页按相同种子配对并列出个人存活的 Wilson 95% 区间，仅作小样本参考。不能用区间是否重叠代替配对检验，也不能把名次当作对真实玩家或新种子的泛化结论。

评分来源见 [personal_outcome.py](../src/ash_rl/personal_outcome.py)。例如顺序落位和中线部署同时存活 7 局，同时淘汰 18 局，只有前者存活 4 局，只有后者存活 3 局。

## 4. 复验与提交

1. 使用版本固定的同一策略跑满 32 局，不跨局更新权重。训练种子和测试种子应分离。公开调参次数、模型和数据来源、专家规则、推理搜索预算、设备与耗时。
2. 只允许当前可见观测与本局历史。禁止按种子或局序查表、读引擎隐藏状态、利用其他座位接口、重置失败局或从多次运行中挑选单局拼接。发现规则漏洞请单独报告。
3. 在[榜单](https://stronghold-gym.orange-plum-1707.chatgpt.site/#ranking)本地对比，运行 `verify.py`，再开[成绩提交 Issue](https://github.com/PINKCONCRETE/stronghold-gym/issues/new?template=benchmark.yml)。提供固定版本公开链接、可复现的方法、复验输出与完整 JSONL。不要提交私人数据、可执行文件或权重。
4. 维护者核对说明，在可信的原版仓库中仅将提交记录当作文本处理，重放所有决策，核对掩码、座位、终局和四席结果。复放成功且方法通过人工审核后再更新榜单。发现错误时可在原 Issue 提交复验材料并更正。

**复验能力有限。** 动作记录能证明固定引擎确实产生对应结果，不能单独证明策略未使用隐藏信息。首版不提供在线运行、保密测试集、实时排名、强制算力上限或自动反作弊。

## 5. 首发记录和复现

[顺序落位](web/results/scan.jsonl) 和 [中线部署](web/results/center.jsonl) 共用经济、选项和装备逻辑，部署时分别取首个合法空格和靠中线的合法空格。[Tiny PPO](web/results/tiny.jsonl) 是从随机初始化开始的一次 CPU 更新。精确复验使用公开动作文件，重新训练时硬件及库版本可能影响采样结果。

```sh
uv run --no-sync python arena/panel.py --policy scan --out runs/scan.jsonl
uv run --no-sync python arena/panel.py --policy center --out runs/center.jsonl
uv run --no-sync python arena/verify.py arena/web/results/scan.jsonl
uv run --no-sync python arena/verify.py arena/web/results/center.jsonl
uv run --no-sync python arena/verify.py arena/web/results/tiny.jsonl
```

每条 JSONL 包含 `seed`、`learner_seat`、`controlled_seats`、`opponent`、`rules`、`encoding`、`decisions`、`actions`、`seats` 和 `victory`。动作格式为 `[seat, primary, slot, direction]`。文件 SHA-256 按 LF 换行计算。摘要见 [board.js](web/board.js)。

## 6. 单项挑战

网页只展示下列 22 个预先结算的候选，不宣称搜索了所有合法动作。单步得分与整局名次互相独立。动作记录不含游戏画面，棋盘按固定状态的格子与干员位置绘制。

| 题目 | 固定条件 | 网页候选和计分 |
|---|---|---|
| `facing` | R2，角峰与灰喉初始朝右 | 任选一人原地改朝上、下、左，比较本席全波伤害。6 个动作 |
| `economy` | R2，5 金，升本价 4 金 | 买第 1 张、刷新或升本。一次升本且至少剩 1 金得 1 分 |
| `alliance_defense` | R3，第 1 席撤空防线 | 第 2 席直接就绪或撤回一人，比较其他三席损失。当前 5 种选择均为 0，区分度有限 |
| `r14_equip` | R14，天马之盔 | 8 位场上干员各自携带，比较团队共享首领血池进度。手牌携带者未纳入网页选项 |

```sh
uv run --no-sync ash-stronghold-bench
uv run --no-sync ash-stronghold-bench --puzzle facing --action 48 10 3
uv run --no-sync ash-stronghold-bench --puzzle r14_equip --action 36 17 0
uv run --no-sync python arena/tasks.py
```

维护者可运行 `uv run --no-sync python arena/render.py` 重放登记的全部策略与单题并重建 `arena/web/board.js`。在 `arena/web/` 提供静态 HTTP 服务即可预览。页面不依赖第三方分析脚本、CDN 或外部数据库。

## English

**Open 32** is a public development panel for a single policy in a four-seat cooperative offline simulator. Install the [CPU environment](../README.md#快速开始), implement `act(obs)` in [agent.py](agent.py), and run the three commands in section 2. The default example uses the center heuristic. One call returns `(primary, slot, direction)`. Only visible observations and in-game history are permitted.

Each policy plays 32 fixed seeds with three built-in bots, eight trials per seat. The primary metric is individual survival at full settlement. Mean personal Boss damage share assigns zero to eliminated and non-participating seats. Team victory is a separate metric. Results are descriptive, with no hidden test split or claim about live-game performance.

Use the [leaderboard](https://stronghold-gym.orange-plum-1707.chatgpt.site/#ranking) for local comparisons. Submit a [public issue](https://github.com/PINKCONCRETE/stronghold-gym/issues/new?template=benchmark.yml) with a reproducible method, version, training and inference disclosures, and the complete JSONL. A maintainer reviews the method and replays the actions using the pinned referee. No checkpoint upload is needed.
