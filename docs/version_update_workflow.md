# 卫戍协议新版本升级与数据编译工作流（Version Update Runbook）

## 规程下半本地规则同步（2026-12-08）

上游 dev 基线为 `9a372d70f35e8d98cdfcbf47bed885be0e17cc27`。本地引擎固定在
`f25db97670dc3562e12d36600449f99dc8d8e020`。此提交由本地独立补丁组成，跨机器复现时须先取得对应 Git 对象。
单人 20 通过 V3_1_1 的 `solo20EnemyScaleSource` 使用同盟终极成长行，属于 [ASSUMED]。
使用精确环境时指定 `mode_single_20`。六版内容指纹见 `src/ash_core/shard_metadata.py`，
每种配置的评测锁另含模式、数据、引擎与动作及观测代码。两者各自校验。

四项固定评测按原种子、原动作重放。经济、朝向和联防的参考分相同，R14 装备题的
Boss 血池进度由 0.2787833037 变为 0.3388267917，独立复跑一致。旧分片保留原指纹，
不得改写元数据以通过新规则准入。旧 checkpoint 的加载兼容性须按网络与编码版本核对，
历史分数属于旧规则，新规则下的策略性能需要重新评测。

复核命令为 `cargo test --offline --locked`、`python -m pytest tests/test_v3_1_1_upgrade.py tests/test_stronghold_bench.py`
以及 `python -m pytest tests/test_human_replay_import.py`。WebSocket 用例需要可建立回环连接。

## v0.4.2 复核（2026-12-06）

子模块为 `41776f6c`。上、下半沿用 `act3autochess@V3_1` 和 `act3autochess@V3_1_1`。下半的 gym IR 有 288 个干员条目（含变体）、72 个自选干员、116 个装备条目、26 个羁绊、61 个盟约和 342 个敌人。按版本绑定数据再调用上游 `kitCoverage()`，可选技能覆盖 359/359，默认技能覆盖 142/142。tactical 和 surrogate 继续按现有 ID 散列编码，每帧分别为 20,303 和 9,790 字节。

四个 stronghold_bench 决策点保留原 seed、前缀和动作，并在新引擎重放。经济与 R14 的状态哈希变化，朝向和联防的状态哈希复现。R14 穿装参考动作使共享血池进度达到 0.27878330371742344。独立的单席 R14 矩兽夹具保留原阵容和敌人抽取，读取当前路线、血量与关卡覆盖值后为 2,019 tick、67.300 秒、13 击杀；旧 spec 内嵌的一格阻挡覆盖值缺少本次的两格设置，原样回放为 63.033 秒、12 击杀。

分片记录来源版本与上游内容指纹 `cs`，读取时先检查编码，再检查内容指纹。旧人类日志在重算动作前校验原始头部。升级时用 `test_release_fingerprints` 对比上游六个官方内容集。缺失来源的旧分片须从可核验的来源重新采集。策略晋级另行校验 checkpoint 的子模块 SHA、规则、训练数据和评估套件。

本手册复现并封装了 `Stronghold-Protocol` 与 `stronghold-gym` 联动的新赛季/新序列升级流水线（例如从 `act3autochess@V3_1` 升级到未来的 `act3autochess@V3_2` 规程·序列Ⅱ 或 `act4autochess`）。

---

## 路线 A：上游已同步新版本（最快，1 分钟）

如果上游 `sganggs/Stronghold-Protocol` 已经发布新版本：

```powershell
# 1. 拉取子模块最新提交
git submodule update --remote third_party/stronghold-protocol

# 2. 跑新旧版本机制与黑板差量审计
uv run ash-data audit-version `
  --base-version act3autochess@V3_1 `
  --version act3autochess@V3_2 `
  --output runs/audit_v3_2.md

# 3. 跑回归测试确认无头环境与观测维度零破坏
uv run pytest -v

# 4. 载入上一版本 RL 权重做跨版本 Continual PPO 微调
uv run ash-train --game-version act3autochess@V3_2 --teammates mixed
```

---

## 路线 B：独立跟进官方新版本（上游尚未更新时）

### 第 1 步：确认官方原始数据仓库与 Commit SHA
- 主源（结构标准）：`https://github.com/Kengxxiao/ArknightsGameData`（`source: 'kengxxiao'`）
- 快源（解包往往更早发布，支持自动格式归一化）：`https://github.com/ArknightsAssets/ArknightsGamedata`（`source: 'arknightsassets'`）

### 第 2 步：一键生成新版本 Profile 脚手架
```powershell
uv run ash-data scaffold-version `
  --version act3autochess@V3_2 `
  --season act3autochess `
  --subversion V3_2 `
  --source kengxxiao `
  --source-sha <40位CommitSHA> `
  --output third_party/stronghold-protocol/tools/versions/act3autochess-v3_2.mjs
```
在 `third_party/stronghold-protocol/shared/versions.js` 的 `VERSIONS` 数组中追加对应条目。

### 第 3 步：拉取官方表并确定性编译 15 张游戏数据
```powershell
Set-Location third_party/stronghold-protocol
node tools/build-data.mjs --version act3autochess@V3_2
```
该命令会自动拉取并缓存至 `.cache/gamedata@<sha>/`，完成干员/技能/模组/盟约/驻守特质/装备/指令/敌人/波次/SPFA 地图路径编译与引用完整性校验。

### 第 4 步：自动化机制缺口与黑板审计
```powershell
Set-Location ../..
uv run ash-data audit-version `
  --base-version act3autochess@V3_1 `
  --version act3autochess@V3_2 `
  --output runs/audit_v3_2.md
```
审计报告会自动汇总三项检查：
1. **IR 实体增删改清单**（新增/变动干员、敌人、装备）；
2. **`bb-audit.mjs` 黑板覆盖率**（新增 buff key、新增/缺失黑板字段、未知触发规则）；
3. **`kit-coverage.mjs` 技能手写覆盖率**（未手写技能在 Day 0 自动走 `genericKit` 黑板通用引擎兜底，不阻塞训练）。

### 第 5 步：按审计清单补齐专属机制 & 回归校验
1. 针对新增特殊干员在 `server/sim/content/kits/ops/` 按「一干员一文件」补写专属 Kit，或在 `bonds.js`/`bosses.js`/`items.js` 补新效果 handler；
2. 如有新巨型领袖受击箱或新场景，本机有 PC 端时可运行 `third_party/stronghold-protocol/tools/local-extract/extract.py`；
3. 运行 `uv run ash-bench --game-version act3autochess@V3_2 --cross-play --seeds 5` 确认 `sim_err == 0`；
4. 用属性语义编码的 `StrongholdEntityPolicy` 加载旧版本 `.pt` 权重继续微调，无需从零重训。
