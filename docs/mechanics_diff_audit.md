# 卫戍协议：规程 机制差异审计清单（Mechanics Diff Audit）

本表对照 **PRTS Wiki**、**黑蓑影卫攻略组** 公开资料、上游确定性引擎 `Stronghold-Protocol` 以及真机 `arknights-harness` 战报，持续追踪仿真引擎与真实线上版本的差异。

| 编号 | 机制类别 | 真实游戏 / PRTS / 黑蓑核验结论 | 仿真建模位置 | 当前状态 |
| :--- | :--- | :--- | :--- | :--- |
| M-01 | 常规逻辑帧与帧对齐 | 常规战斗以 **30 逻辑帧/秒** 运行；攻击间隔、前摇、后摇均取整数逻辑帧；索敌每 **3 帧** 扫描一次 | `ash_sim.tick_scheduler` | 已建数学模型与单测，待与 Node 内核对齐 |
| M-02 | Boss 阶段 20 帧与低帧判定 | Boss 阶段可切换至 **20 帧** 逻辑步长，高负载掉帧时倒计时正常走但高频伤害与索敌窗口会出现判定损耗 | `ash_sim.tick_scheduler` | 已提供 `phase_tick_rate` 与域随机化钩子，待实机战报标定 |
| M-03 | 索敌与仇恨优先级 | 阻挡优先 > 特殊嘲讽/权重 > 距蓝门剩余路径最短；空中/隐匿过滤；仇恨遵循最后部署（Last-deployed）覆写 | `ash_sim.targeting` | 已建独立参考引擎与单测 |
| M-04 | 终极模拟高压系数 | 敌方数值拉满（不向下削弱）；自第 3 轮次起全体敌方移速提升至 **115%**；双侧领袖与高压机变 | `ash_core.config.ModeConfig` | 已建配置与不变量测试，待对接版本波次 IR |
| M-05 | 同盟模拟限时与轮选 | 休整期 **70 秒**；机变阶段 **6 选 1**，4 人顺位轮选（首人 **30 秒**，其余 **16 秒**） | `ash_core.config` + `arknights_harness.base.timer_guard` | 已在双仓库契约中对齐 |
| M-06 | 同盟联防与最终领袖轮 | 非完美作战触发未失守队友进入**联防阶段**（联防不叠盟约层数）；最终领袖轮全队目标生命**合并** | `ash_sim.env` / Node 后端 | 待 M2 接入无头 Node 后端后补全联防回归单测 |
| M-07 | 共享卡池与装备二合一 | 联机高星干员共享卡池（买断扣减、售出/战败回流）；每名干员最多佩戴 **2 件装备**，2 件同名初始装备自动合并进阶 | `ash_data.ir` + `ash_sim` | 已建 Schema 校验，待对接版本卡池生成表 |
| M-08 | 上游 V3_1 干员技能异常 | 实测 `act3autochess@V3_1` `coop ABYSS` seed=7 下游运行发现上游引擎 `chess_char_2_10_a` 在 `skill.onTick` 报 `Cannot read properties of undefined (reading 'init')`（原生 `legacy` 同样触发，Battle 异常隔离捕获未崩溃） | `third_party/stronghold-protocol` | 已复现记录，后续跟踪上游修复或在补丁层隔离 |
