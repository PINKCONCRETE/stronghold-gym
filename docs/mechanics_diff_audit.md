# 卫戍协议：规程 机制差异审计清单（Mechanics Diff Audit）

本预览版的 Rust 实现按固定的 Stronghold-Protocol 提交 f25db976 验收。具体支持的开局、逐帧战场、共享血池和未覆盖的回调见[原生覆盖清单](../research/v7/COVERAGE.md)。[对照测试](../tests/test_v7_native_field.py)逐步比较状态、随机数与结算，[回合切换测试](../tests/test_v73_opening_unite.py)固定动作并复核恢复点。遇到尚未实现的机制时，原生入口返回错误。完整对局的参照实现仍是 Node.js。

[开局差分](../tests/sim_mechanics/test_native_prep.py)覆盖复奏进度标记、开局赠卡、牌库和手牌、同名实例、部署后朝向及进入第二轮的结算。战斗端仅接受已核对的复奏显示字段，双晋升奖励选择仍需单独验收。乌萨斯的临时层数转换按实际注册的准备阶段事件和站场条件处理。敌人折射与死亡污染区对照上游 [archetypes.js](https://github.com/sganggs/Stronghold-Protocol/blob/f25db97670dc3562e12d36600449f99dc8d8e020/server/sim/content/enemies/archetypes.js)，[九组战场](../crates/ash-sim/tests/enemy_zones.rs)复核状态、污染伤害时点和终局。新版规则的卡池和时序变化单独走[预览复核](native-workflow.md#跟进上游)。

Rust 移植的机制核验以冻结的试玩引擎为参考。M12 地空混合编队的飞行路线、加速格及阻挡回归见[阶段 2 的逐 tick 记录](../research/RUST-STAGE2.md)。

本表对照 **官方客户端解包/反汇编（IL2CPP `GameAssembly.dll` + `Kengxxiao/ArknightsGameData`）**、**PRTS Wiki**、**黑蓑影卫攻略组 / 社区实测录像** 以及上游确定性引擎 `Stronghold-Protocol`，持续追踪离线仿真环境与真实线上版本的吻合度及剩余差异。

| 编号 | 机制类别 | 真实游戏 / IL2CPP / PRTS / 黑蓑核验结论 | 仿真建模位置 | 还原度与当前状态 |
| :--- | :--- | :--- | :--- | :--- |
| M-01 | 常规逻辑帧与帧对齐 | 常规战斗 **30 逻辑帧/秒**；攻击间隔/前摇/后摇整数帧结算 | `ash_sim.tick_scheduler` + `rl_bridge.mjs` (`PhaseTickBattle`) | **已对齐**：`PhaseTickBattle` 常规/联防固定 30 FPS |
| M-02 | Boss 阶段 20 帧与掉帧抖动 | Boss / 隐秘核心阶段可切换至 **20 帧** 逻辑步长，低帧率对高频伤害与索敌有判定损耗 | `rl_bridge.mjs` (`PhaseTickBattle`) + `TickRateConfig` | **已零侵入注入**：`boss_fps=20` 与可选 `boss_jitter` |
| M-03 | 索敌、阻挡、碰撞与仇恨 | 官方碰撞半径 **0.25 格**、接触阻挡半径（地面 **0.7071** / 空中 **0.8944** / 装置 **0.4472**）；阻挡 > 特殊优先级 > 嘲讽 > 最后部署；隐匿/迷彩/起飞对地规避/30万 Boss 单次限伤 | `third_party/stronghold-protocol/server/sim/` (`blocking.js`, `targeting.js`, `attack.js`) + `ash_sim.targeting` | **高拟真还原**：已由客户端实测与 PRTS 校对，支持 283 个手写干员技能 |
| M-04 | 出怪与战斗力换算算法 | 客户端 `RandomEnemyGenerater` IL2CPP 还原：每局抽 3 种随机特训类型（各 3 轮）+ 6 轮 `SPECIAL` 洗牌排满 15 轮；占位替换按 `P(k)=HP+5·ATK+3·DEF+3·RES` 与 `beFactor` 经银行家舍入截断 `[1, 5]`；地面轮丢弃飞行占位、飞行轮丢弃地面占位；终极 R3 起移速 ×1.15 | `third_party/stronghold-protocol/server/match/waves.js` | **官方客户端算法还原**：含悬赏插窗 `_InsertSpActionToNormal` 与联防分流 |
| M-05 | 地图路线与寻路 | 客户端 `Torappu.Battle.SPFA` 还原：4 方向 SPFA 流场（箱子代价 1000）+ Bresenham 视线平滑；19×21 官方地图、高低台/围栏/传送门/吹风机/深水区/加速格 | `third_party/stronghold-protocol/server/sim/grid.js` | **官方算法还原**（含少量可阻挡优先修正，可通过逐帧动画叠加 SPFA 路线直观核验） |
| M-06 | 共享卡池与装备库存 | 单人每卡 **12/14/18/16/8/5** 张 + 实测特例（如缪尔赛思 4 张），同盟 **×2**；精锐占 3 张；商店展示不锁库存，已展示卡片超买记负账（`overdraw` / `SharedItemPool.debt`），出售/淘汰精准回流；规程·序列Ⅰ 含 5 格永久装备区与半数核心盟约灰化 | `third_party/stronghold-protocol/server/match/pool.js` | **已实现共享库存**；⚠️ **两项 `[ASSUMED]` 待持续标定**：① 商店各阶刷出概率官服未公开，当前按剩余副本数加权（`copyWeighted`）；② `act3autochess@V3_1` 卡池副本数暂沿用第二期实测值（`tables.stock: null`） |
| M-07 | 同盟联防、最终领袖与防过拟合队友池 | 非完美作战触发最多 2 名完美队友进联防（保留残血与技力、不叠层）；最终攻势两两分场共享 Boss 血池与合并团队 LP；训练/评估支持 4 套内置队友策略（`legacy`/`ioleta`/`adaptive`/`ioleta-adaptive`）混合采样 | `rl_bridge.mjs` (`botStrategySeats`) + `ash-bench --cross-play` | **已接入跨策略交叉评估与混合队友池**，防止模型只学会配合自己的副本 |
| M-08 | 上游 V3_1 干员技能异常 | 实测 `act3autochess@V3_1` `coop ABYSS` seed=7 触发上游引擎 `chess_char_2_10_a` 在 `skill.onTick` 报 `Cannot read properties of undefined (reading 'init')`（原生 `legacy` 同样触发，Battle 异常隔离捕获未崩溃） | `third_party/stronghold-protocol` | 已复现记录，后续跟踪上游修复或在补丁层隔离 |
| M-09 | 客户端素材与场景本地抽离 | 可直接从本机《明日方舟》PC 客户端提取 3D 棋盘、官方特效、敌人受击箱与召唤物模型；无客户端时通过开源镜像或纯离线 Canvas 逐帧动画运行 | `third_party/stronghold-protocol/tools/local-extract/` + `ash_rl.battle_viewer` + `ash-serve-ai` | **双模式可用**：离线零下载 Canvas 逐帧回放 + `sp-ai/1` 实时对接 Spine/3D 客户端 |
| M-10 | 寄生者召唤的[大君之赐](https://prts.wiki/w/大君之赐) | [寄生者](https://prts.wiki/w/萨卡兹子裔寄生者)周围的敌人被击倒后出现移动子体，普通战斗漏过一只扣 1 点生命。子体不增加预设波次总数。 | 单人裁判的 `kitAcpara`，上游 [#1086](https://github.com/sganggs/Stronghold-Protocol/pull/1086) | 检查扣血、完美作战和波次总数。联防运行时召唤物沿用原结算。 |
| M-11 | [残党乐团管乐家](https://prts.wiki/w/残党乐团管乐家) | 眩晕需沉郁变奏。规程内保持攻击叠层，命中后消耗。 | 单人裁判的 `kitLtnclr` | 两个敌人变体都须实际命中阻挡者，消耗层数且没有眩晕。 |
| M-12 | 罗比菈塔的[全自动造型仪](https://prts.wiki/w/全自动造型仪) | 造型仪有禁疗和无敌，随[罗比菈塔](https://prts.wiki/w/罗比菈塔)离场。 | [单人裁判 ca1fe23d](https://github.com/PINKCONCRETE/Stronghold-Protocol/commit/ca1fe23db016241a3b4d79bbec52c14f433d9a8b) 的 `ver-robrta.js` | 同图核对手摆和自动放置。罗比菈塔、凯瑟琳和白铁的五种装置分别对照普通地块和活性源石，白铁二技能装置保留自身消耗，机动盾牌仍会受地块伤害。[ASSUMED] 手摆装置占用开场库存，有手摆时二技能只补库存。 |
