## 变更说明
- 本次改动解决的问题与核心实现：

## 审查自检清单
- [ ] 已运行 `ruff check`、`ruff format --check`、`mypy src tests` 与 `pytest` 且全部通过
- [ ] 未破坏单向依赖边界（`ash_core` 独立，`ash_sim` 不依赖 `ash_rl` 或 `arknights_harness`）
- [ ] 涉及战斗帧率/索敌/生成逻辑变更时，已补充 `tests/sim_mechanics/` 回归单测并更新 `docs/mechanics_diff_audit.md`
- [ ] 未提交任何官方原始解包数据、美术素材或大体积模型权重
- [ ] 如新增第三方参考或依赖，已同步更新 `REFERENCES.md` 与 `THIRD_PARTY_NOTICES.md`
