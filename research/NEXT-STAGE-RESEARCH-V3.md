# 小模型、采样规模与对手分布

## 可核查的规模

AutoTavern 论文第 6 节给出单阶段约 3.1 亿决策、57 万局、300 次 PPO 更新。其 18M 模型是宽 384、8 层的实体 Transformer，掩码后从 245 项动作里选择。作者用同一裁判复测了 23 个版本；从同一起点训练相同预算，更贴近实战的对手库将主测第一名率从 20.9% 提至 27.2%。Rust 源码将受控席索引与并行对局索引分开。ASH 采用相同的计数区分，按对手校验和固定评测面板。对手从真实规则下完整经营，避免用阵容强度的快照替代共享卡池竞争。[论文 §6、附录 C](https://arxiv.org/html/2610.33845v1) · [批量环境实现](https://github.com/MCG-NJU/AutoTavern/blob/1c2086a997afde46d68c6c5992cab194ddcfce88/crates/taverngym/src/batch.rs)

SpireNet 作者在训练谱系中记录了 S25 的 4M SILENT 线 145 亿 samples（留出集 810/1,000），以及 v2.0 的 4M IRONCLAD 线累计 213.9 亿 samples。发布权重取自各自训练线的中间点。作者在约 180 核、4 张 RTX 5090 上报告 4M 得到 5.5–7 万 samples/s。16–32 个 actor 各持有 50–60 个游戏宿主，二进制帧集中推理；系统还会自动执行唯一合法动作并抽稀部分高置信决策。因此这些数字可说明长期训练线的规模；换算成 ASH 的独立学习席决策需要相应逐步计数。S25 的实际配置为每批一遍、minibatch 4096、GAE 的 γ=1、λ=0.99。[训练系统、谱系及报告口径](https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/docs/TRAINING.md) · [S25 配置](https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/py/configs/runs/S25-silent-4m-ppo.json)

## 对 Stronghold 的决定

| 问题 | 采用的实现或判据 |
|---|---|
| 模型容量与预算 | 从 3.82M 和 7.59M 同决策预算、同对手、同规则比较。提取 100 万、1,000 万、3,000 万附近的完整批次做配对评测。历史 100M 模型采用宏动作接口；容量优势、动作表达和历史样本质量要分别验证。[历史 PPO 审计](PPO-FAILURE-AUDIT.md) |
| 训练瓶颈 | 批量 CPU 对局、按实际行动的策略分组推理、分列 rollout 与更新耗时。先测同步批的负载差异。仅当同步等待或 GPU 拷贝实测占主导时才试双缓冲；届时增加策略版本、样本滞后与丢弃计数。[EnvPool](https://arxiv.org/abs/2206.10558) · [Sample Factory](https://proceedings.mlr.press/v119/petrenko20a.html) · [PufferLib 的 CPU/CUDA 环境入口](https://puffer.ai/docs.html) |
| 目标与评测 | 每席各自的 GAE 与两个价值目标。主面板用未见的完整多人局，以整局配对。训练时可试课程和历史对手，晋级时固定对手。[CleanRL PPO](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo.py) · [Procgen 泛化实验](https://proceedings.mlr.press/v119/cobbe20a.html) · [AlphaStar 联赛](https://deepmind.google/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/) |
| 搜索 | 分离可见观测、完整裁判状态、重采样未来。按配对未来淘汰候选后，用独立未来测所选动作。训练样本、困难局面和最终测试局按原对局隔离。单棋盘验证区间含零，暂保留原始收益供诊断。[OpenSpiel 游戏状态与信息集](https://openspiel.readthedocs.io/en/latest/concepts.html) · [KataGo 搜索训练](https://arxiv.org/abs/1902.10565) · [本库公开站位题实测](v3/position-halving.json) |
| 搜索蒸馏与部署 | 当教师在独立原局上可持续提高个人目标后，才将访问分布或配对候选分数用于 ExIt。会改变模拟成本的教师调用要单独计数。决策服务与训练端继续共用公开特征和合法动作；SpireAdvisor 的运行时一致性测试可作参考。[SpireNet 教师、困难样本和 Advisor 源码审计](NEXT-STAGE-RESEARCH.md) |
