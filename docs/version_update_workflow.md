# 卫戍协议新版本升级与数据编译工作流（Version Update Runbook）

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
