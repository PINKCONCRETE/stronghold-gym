# 4× NVIDIA B20Z 大规模强化学习训练与对照实验指南

本指南面向 **4× NVIDIA B20Z（Blackwell SM 10.0，单卡 ~180 GB HBM3e，总计 ~720 GB 显存）** Linux 服务器，支持零人工先验（Zero-Prior）从极速模拟起步的自动梯度课程 PPO、通关门控 Boss 伤害占比对抗目标，以及 **「队友可见（`full`）vs 队友盲视（`blind`）」** 双版本严格对照实验。

---

## 1. 六档模型规模预设（RTX 4060 本地调试 ↔ 4× B20Z 4B 扩训）

同一套代码、同一套 122-token 全信息观测与 107 维 Pointer 动作契约，直接通过 `--model-preset` 切换规模：

| 预设名 | 结构 | 总参数量 | 单步激活参数 | BF16 训练显存（单卡） | 推荐场景 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `tiny_1m` | 2L / d=128 / 4H | ~0.8M | ~0.8M | < 0.5 GB | 本机 RTX 4060 单测与冒烟 |
| `base_15m` | 6L / d=384 / 6H | ~12M | ~12M | ~1.5 GB | 本机 RTX 4060 快速验证课程曲线 |
| `large_120m` | 12L / d=768 / 12H | ~90M | ~90M | ~3 GB | 4× B20Z 快速基线（强烈建议先跑一组做对照） |
| `xl_600m` | 18L / d=1536 / 16H | ~520M | ~520M | ~12 GB | 4× B20Z 高性价比稠密主力 |
| **`moe_4b`** | **21L / d=1280 / 16 专家 Top-2** | **~4.1B** | **~630M** | **~66 GB** | **4× B20Z 推荐 4B 方案**：总容量 4.1B（不同专家自动分化负责各核心盟约与 Boss 爆发），激活仅 630M，推理快且 PPO 梯度更稳 |
| **`dense_4b`** | **36L / d=3072 / 24H** | **~4.1B** | **~4.1B** | **~68 GB**（加 `--grad-checkpoint`） | 4× B20Z 全稠密 4B 极限力大砖飞 |

> 单张 B20Z 有 ~180 GB HBM3e，无论 `moe_4b` 还是 `dense_4b` 都能在 BF16 + FP32 AdamW 下单卡放满并走纯 DDP（4 卡同步梯度），无需跨卡 FSDP 参数搬运，最大化采样推理吞吐。

---

## 2. 一键环境初始化（B20Z 服务器首次运行）

```bash
git clone <你的仓库地址> stronghold-gym
cd stronghold-gym
bash scripts/setup_b20z.sh
```

脚本会自动检测 B20Z GPU 与 CPU 核数、校验 Node.js ≥ 22、拉取 `third_party/stronghold-protocol` 子模块、安装 `uv` + Python 3.11 + CUDA 12.8 PyTorch（支持 Blackwell SM 10.0）并跑通全部单测。

---

## 3. 启动自动梯度课程 + `full` vs `blind` 双版本对照训练

自动课程顺序（零人工 BC 数据，胜率达标后 4 卡 DDP 同步晋级）：
`stage0_solo_rapid（极速模拟 9 轮）` → `stage1_alliance_standard（同盟标准）` → `stage2_alliance_hazard（同盟险境）` → `stage3_alliance_extreme（同盟绝境）` → `stage4_alliance_ultimate（同盟终极 + Boss 20 FPS + 掉帧抖动）`。

```bash
# 1. 推荐：先用 large_120m 快速跑通 full vs blind 两组 500 万步，验证曲线与吞吐
bash scripts/train_b20z_ablation.sh --preset large_120m --visibility both --timesteps 5000000 --envs-per-gpu 20

# 2. 主力 4B Sparse MoE（4.1B 总参 / 630M 激活），自动依次跑完 full 与 blind 两版本
bash scripts/train_b20z_ablation.sh --preset moe_4b --visibility both --timesteps 20000000 --envs-per-gpu 16

# 3. 如需全稠密 4B（建议开 --grad-checkpoint 留足大 batch 激活显存）
bash scripts/train_b20z_ablation.sh --preset dense_4b --visibility full --grad-checkpoint --timesteps 20000000 --envs-per-gpu 16 --minibatch 128 --lr 8e-5
```

> CPU 并发建议：`envs-per-gpu` 设为 `物理 CPU 核数 / 4` 的 80% 左右（例如 128 核服务器设 `--envs-per-gpu 24`，4 卡共 96 个独立 Node.js 仿真进程）。

---

## 4. TensorBoard 实时对比与逐帧动画复盘

```bash
# 在同一面板直接叠图对比 full vs blind 的胜率、Boss 伤害占比与卫戍之星 MVP 率
uv run tensorboard --logdir runs/b20z/tb --bind_all

# 训练完成后，对 full / blind 两个 best.pt 跑严格同种子跨队友交叉评测
uv run ash-bench --cross-play --teammate-visibility both --seeds 20 \
  --checkpoint runs/b20z/moe_4b_full/checkpoints/best.pt

# 导出单局逐帧战斗动画 HTML，拖回本地浏览器直接播放复盘
uv run ash-viz --policy ppo \
  --checkpoint runs/b20z/moe_4b_full/checkpoints/best.pt \
  --teammates mixed --seed 7 --frames \
  --html runs/b20z/replay_moe4b_s7.html
```
