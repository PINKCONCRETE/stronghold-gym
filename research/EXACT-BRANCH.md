# Node 精确决策分支

`ExactBranch` 在 StrongholdBench 的 `DecisionPoint` 上复用 Node 精确引擎、按 seed 与回合重置、逐步重放席位及动作前缀，并检查规则与最终状态摘要。每个分支独占一个 worker。序列化数据包含私有 seed、模式、内容 ID、规则指纹、编码版本、控制席、起始回合、前缀及状态哈希，适用于裁判与复现实验。

```python
import json
from contextlib import closing

from ash_core import tactical_schema as tac
from ash_rl.exact_branch import ExactBranch
from ash_rl.stronghold_bench import SUITE, DecisionPoint

point = DecisionPoint.model_validate(json.loads(SUITE.read_bytes())["economy"]["point"])
with closing(ExactBranch(point)) as root:
    saved = root.save_state()
    with closing(root.clone_state()) as left, closing(ExactBranch.load_state(saved)) as right:
        left.step((tac.TACTICAL_UPGRADE, 0, 0))
        right.step((tac.TACTICAL_REFRESH, 0, 0))
    assert root.save_state() == saved
```

验收覆盖不同合法动作、相同动作跨战斗到下一轮、完整观测字节、返回席与奖励、商店、结算记录、恢复后的诊断状态，以及错误内容/编码拒绝。摘要输入包含玩家公开及私有状态、卡池、装备债务、抽波和商店等 RNG、排程队列及 tactical worker 的决策记录。对于有前缀的决策点，重放前启用 worker 的结算跟踪，以便恢复最近一次战斗的结算明细。

该接口只能保存仍可行动的决策点。战斗由确定性重放恢复；还原开销随起始回合和前缀增加。Rust 已支持在受覆盖的战斗内部直接克隆，并通过飞行中途的独立分支测试。完整 Rust 对局的持久化和批量 Gym 接口留待商店与多人调度移植。搜索端单独接受公开棋盘及外部采样编号。验证命令为 `python -m pytest tests/test_exact_branch.py tests/test_stronghold_bench.py`。
