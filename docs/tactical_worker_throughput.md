# 四席 tactical worker 吞吐复测

2026-12-06，在 `7fb5c00` 上使用第一批的 `scratch/throughput/envbench.py` 复测。环境为 Windows、i7-13650HX、Node 26.13.1、Python 3.11.18，协议子模块为 `2e572d7e`。前次报告的训练基线为 105.08 环境步/秒。本次改动的收益采用同机交错测量。

## 闭环策略

调用 `envbench.run(False, 3)`，四席由脚本策略控制，启用 `training_worker`，关闭 surrogate 和 bot rehearsal。每个新 worker 用 seed 100 预热。101–103 共计 655 步，只累计 `env.step` 时间。两种实现按 A、B、B、A 顺序各跑两次。

| 实现 | 第一次（步/秒） | 第二次（步/秒） | 总步数 / 总时间（步/秒） |
|---|---:|---:|---:|
| A：现行 worker 拼接响应头与二进制观测，单次写出 | 135.25 | 133.03 | 134.13 |
| B：在临时 worker 中用 stdout 的 cork、两个 write 和 uncork 合并写出 | 133.45 | 132.40 | 132.92 |

B 的合计吞吐下降 0.90%。各轮的非法动作、模拟错误和对局错误均为零。现行输出路径见 `src/ash_sim/node_worker/tactical_bridge.mjs:1495`。

## 已知动作前缀的批处理

另用相同脚本记录完整的动作序列，在独立 worker 上每次把最多八条换行分隔的 step 请求一次写入 stdin，按顺序读取每条响应头及其声明长度的观测。相同 655 步，逐步往返为 117.90 步/秒，批量回放为 118.27 步/秒（+0.31%，单次对照）。在线 PPO 需要先得到下一席的观测及合法动作掩码才能选下一步。其训练入口已按独立对局合并推理并派发动作。见 `src/ash_rl/tactical_ppo.py:528`、`src/ash_sim/tactical_env.py:483`。

对 A、B 和八步批处理逐帧比较 SHA-256，覆盖 reset、每次 step 和终局。每帧哈希包含原始观测字节与按键排序的 JSON 数组 `[seat, reward, done, info]`，下表为各局原始帧哈希串联后的 SHA-256。三种方式全部逐步相等。参考轨迹生成器见 `tests/test_tactical_throughput.py:26`。

| Seed | 环境步 | 轨迹 SHA-256 |
|---:|---:|---|
| 101 | 218 | `f36e0144c0a218e120260120a10a75518d228c30685ae1ebdfea5b37fc80814e` |
| 102 | 172 | `b9fd667b60f2a65d93fc83fca76db6f9215b09a6a2811d649c0ed72ce8822d99` |
| 103 | 265 | `70e30557abe8dfb7f6d0b48b10335a92c697896f6d11714c50d893b6e10428ea` |

## 攻击参数分配

锁定引擎在 `third_party/stronghold-protocol/server/sim/ai.js:51` 的 `effectiveProfile` 读取技能与选敌覆盖参数。有覆盖时，第 57 行用 `Object.assign({}, base)` 创建对象，再逐项应用覆盖。`updateAlly` 在第 99、110、122 行重新求值，第 127 行把对象交给攻击结算。worker 收到的是战斗结果，无法控制这几个调用点的对象生命周期。攻击参数复用留待引擎仓库验证。此次只提交测量报告。
