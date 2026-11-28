# 贡献与代码审查指南（Contributing Guide）

## 代码规范

- Python **3.11+**，依赖由 `uv` 和 `pyproject.toml` 分组管理（`data`、`sim`、`rl`、`dev`）。
- 合入前必须通过：`ruff check`、`ruff format --check`、`mypy --strict` 与 `pytest`。
- 公开数据结构统一使用 `Pydantic v2` 或 `dataclass(frozen=True)`。
- 提交信息遵循 **Conventional Commits**（`feat:`、`fix:`、`refactor:`、`test:`、`docs:`、`chore:`）。

## 架构与合规审查红线

1. **严格单向依赖**：
   - `ash_core` 不得导入任何其他内部包；
   - `ash_data` 仅可导入 `ash_core`；
   - `ash_sim` 仅可导入 `ash_core` 与 `ash_data`，**严禁导入 `ash_rl` 或 `arknights_harness`**（确保纯 CPU Linux 训练机与 CI 无模拟器和重型视觉依赖）；
   - `ash_rl` 不得在核心训练循环中硬依赖真机驱动。
2. **版本机制对齐**：修改任何战斗逻辑、帧率规则或生成概率时，须同步补充 `tests/sim_mechanics/` 单元测试并在 `docs/mechanics_diff_audit.md` 中标注依据（PRTS / 黑蓑影卫攻略组 / 真机 Parity 回放）。
3. **零官方数据与资产入库**：`data/raw/`、`data/compiled/`、`.cache/` 与任何官方原图均不得提交到 Git。
4. **来源登记**：引入第三方代码或机制参考时，同步更新 `REFERENCES.md` 与 `THIRD_PARTY_NOTICES.md`。
