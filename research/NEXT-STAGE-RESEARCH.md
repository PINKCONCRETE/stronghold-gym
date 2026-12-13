# 搜索、课程训练与部署的实现依据

2026-12-09。三个参考库均按下列提交阅读。ASH 的第一项实验固定为可见局面的一次战术选择，以独立未来样本评分。完整运营和联防的价值要另行测量。

## TavernGym 与 TavernAgent

| 可复核位置 | 实现或论文结果 | 对 ASH 的取舍 |
|---|---|---|
| `crates/taverngym/src/batch.rs` 的 `observe/step/save/load`，`crates/taverngym-py/src/lib.rs` | 每局与每个受控席有各自索引。种子由批种子、游戏号、episode 序号派生。批观测一次填充特征、类别、掩码和就绪位。PyO3 用 `detach` 释放 GIL。serde 恢复游戏和 episode，并检查兼容性。 | 保留 ASH 的 20,303 B 帧和先后行动席，按环境并行。共享血池仍在同一 match 内顺序推进。精确快照与搜索重采样分设入口。|
| `crates/taverngym/src/obs.rs`、`env.rs` 与 Python 导出 | 玩家视角与调试视图有不同入口，环境管理其余席和回合推进。 | 复用可见性表与三段掩码。行动空间规模、战斗时钟和多人时序不同，酒馆单战速度无法用作 ASH 的训练吞吐目标。|
| 论文 §5–6、附录 | 作者描述约 18M 实体模型和 PPO，利用顶尖玩家统计建立按回合取样的对手局面库，再用真实遇到的对手校准；训练和考试用不同库。未见可复跑的 TavernAgent 训练器、校准库及权重。 | 人类数据在这里有校准分布的用途。ASH 还拥有明确带动作的人类数据，可分来源做 BC。暂用固定 Bot 队友、历史策略池检验协作。|
| `tavernbench/tavernbench/{engine,score,chance}.py`、论文 §7 | 40 个场景产生 960 个任务；引擎查询、候选试算和随机战斗估值支持不同题型。评分器分别处理集合、概率 Brier、数值容差和候选价值表。 | 保存整局来源、候选、配对样本、并列解与不确定性，按原局划分。先留出局面，再生成标签。|
| 论文 §4、§8 | 研究角色用验证记录定位规则、编码、对手和目标误差，重测同构建与新种子；复制随机流和线上编码偏差均曾改变后续验收。 | 搜索选择和效果估计使用独立样本，部署沿用同一动作/观测契约。|

源码固定于 [AutoTavern 1c2086a](https://github.com/MCG-NJU/AutoTavern/tree/1c2086a997afde46d68c6c5992cab194ddcfce88)。训练及人类数据的描述来自[论文全文](https://arxiv.org/html/2610.33845v1)。项目站点本次未能访问。[项目站点](https://rizling.top)

## SpireNet 与 SpireAdvisor

| 源码或配置 | 具体行为 | ASH 实验 |
|---|---|---|
| SpireNet `host/SpireHost.{Driver,Obs,Search}`，`py/spire/{actor,learner,model}.py`，`py/configs/runs/S25-silent-4m-ppo.json` | 无头宿主生成决策帧与合法动作，多采样进程供 learner。实体与动作一起编码，批次按尺寸分桶。 | CPU 战斗、GPU 推理分别计时，另测完整标签/秒和 PPO 步/秒。维持 ASH 的条件动作指针。|
| `py/configs/runs/S35-silent-19m-exit.json`，`py/spire/{exit_teacher,exit_buffer}.py` | 巡查学生访问的局面，独立随机流分支复验有收益的修正。配置含合法掩码、软目标上限、旧样本降权与 KL 护栏。该配置同时使用胜负、楼层和 HP 辅助监督。 | 先判定教师在哪类局面能超过 Bot 与学生。一般防守用 LP 和漏怪，Boss 用共享池进度。增设辅助头前须有标签及单项消融。|
| `py/spire/{hard_case,kickstart}.py`，`S48-defect-19m-kick-v01140.json` | 失败种子、有结局的中段快照和罕见胜局按池抽样。冻结教师在同一合法动作集上给学生策略 KL 和价值目标。 | 失败残局按完整对局隔离，同时维持正常起局。小模型和大模型共享编码，记录额外教师推理成本。|
| `py/scripts/solo_curriculum.py` | 按角色统计难度样本及胜率，更新采样混合。脚本中最低样本数 200、阈值 0.15。 | ASH 用独立配对评测控制晋级。5/10/15/20 的难度单调性、团队与单人的迁移均待验证。|
| Advisor `server/advisor_server.py`、`server/spire/{tokenize,public_inputs_v2,critic}.py`、`server/tests/test_torch_env_parity.py` | 部署侧包含公开特征、模型推理、候选和价值估计，已有训练/运行时一致性测试。 | 在现有 HTTP 接口复用同一 visible 帧、合法掩码和版本登记。胜率需对分难度留出终局校准；按合法三元组输出 Top-K。|

源码固定于 [SpireNet 192d5c6](https://github.com/YuuLuo/spirenet/tree/192d5c650e8156481db515c67fc5fa182e6c7a13) 和 [SpireAdvisor 66b1322](https://github.com/YuuLuo/spire-advisor/tree/66b1322b3075e1e424f16dd48362c735d384dc7e)。卡牌的楼层奖、职业阈值和动作枚举都依赖该游戏。

## 待检验的算法选择

1. ExIt 用慢搜索在学生遇到的状态上改进行动，快策略拟合改进分布。若搜索优势只出现在手选题，先用同规则的失败回放复验。[Expert Iteration](https://proceedings.neurips.cc/paper/2017/hash/d8e1344e27a5b08cdfd5d027d9b8d6de-Abstract.html)
2. DAgger 要求在学生状态上取得专家动作，适合修正 BC 的分布偏移。软标签可保存逐候选的配对收益，低置信状态保留原始分数。[DAgger](https://proceedings.mlr.press/v15/ross11a.html)
3. 对运营动作，考虑在合法候选中抽样扩展，用多回合价值估计减少分支。当前已有精确转移，直接验证候选召回率、有限深度与叶估值，比训练潜在动力学更容易诊断。[Sampled MuZero](https://proceedings.mlr.press/v139/hubert21a.html)

三库根许可证均为 MIT。AutoTavern 的 NOTICE 明列第三方游戏内容归原权利人。这里引用设计与配置位置，Gym 内独立实现；Harness 通过 HTTP/JSON 交互。游戏资产、商业宿主与模型权重须分别查其发布条款。[AutoTavern NOTICE](https://github.com/MCG-NJU/AutoTavern/blob/1c2086a997afde46d68c6c5992cab194ddcfce88/NOTICE)
