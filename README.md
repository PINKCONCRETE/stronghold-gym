<p align="center">
  <a href="https://stronghold-gym.orange-plum-1707.chatgpt.site/"><img src="arena/cover.svg" width="100%" alt="Stronghold Gym · AI benchmark for strategy and cooperation"></a>
</p>

<h3 align="center">《明日方舟》卫戍协议 AI Benchmark</h3>
<p align="center">
  <a href="https://stronghold-gym.orange-plum-1707.chatgpt.site/"><b>公开榜单</b></a>　·　
  <a href="https://stronghold-gym.orange-plum-1707.chatgpt.site/#lab"><b>单步实验</b></a>　·　
  <a href="docs/START.md">快速开始</a>　·　
  <a href="arena/README.md">评测协议</a>　·　
  <a href="https://github.com/PINKCONCRETE/stronghold-gym/releases">Releases</a>　·　
  <a href="arena/README.md#english">English</a>
</p>

---

**Stronghold Gym** 为《明日方舟》卫戍协议提供高保真 Gymnasium 环境。用 Python 写一个决策函数，就能跑单人规程 20 或四席终极模拟。训练、评测和回放共用固定版本的上游裁判。

**单核 R13 战场吞吐达到第一季原版裁判的 4.98 倍。** Rust 在 4 个战场共 25,842 个 tick 上逐帧核对通过。完整对局使用加速的 Node 裁判，单核实测 100 局节省 44 秒。

[接入自己的 AI](docs/ai-gym.md)　·　[高保真模拟](docs/ai-gym.md#高保真模拟)　·　[实测数据](docs/ai-gym.md#实测数据)

### 四席评测

| 分组 | 开局 | 用途 |
| --- | --- | --- |
| Open 32 | 32 个固定种子 | 调试策略、回归测试 |
| Frozen 256 · S01 | [256 个随机抽取的种子](arena/frozen256.json)，整季固定 | 正式提交、同组比较 |

[四人协作](https://stronghold-gym.orange-plum-1707.chatgpt.site/#ranking)　·　[单人挑战](https://stronghold-gym.orange-plum-1707.chatgpt.site/#solo)　·　[播报榜](https://stronghold-gym.orange-plum-1707.chatgpt.site/#broadcast)　·　[击杀效率](https://stronghold-gym.orange-plum-1707.chatgpt.site/#efficiency)　·　[叠层榜](https://stronghold-gym.orange-plum-1707.chatgpt.site/#layers)

### 运行

```sh
git clone --recurse-submodules https://github.com/PINKCONCRETE/stronghold-gym.git
cd stronghold-gym
```

按[安装指南](docs/START.md)配置环境。可以先跑一局示例，再把 [agent.py](arena/agent.py) 的 `act(obs)` 换成自己的策略。

```sh
uv run --no-sync python arena/team.py --policy custom --smoke --out runs/first.jsonl
```

[运行正式组与复验](arena/README.md)　·　[训练与回放](docs/START.md#训练一局并复放)　·　[提交记录](https://github.com/PINKCONCRETE/stronghold-gym/issues/new?template=benchmark.yml)

### 单步实验

[在线对比 22 个候选动作](https://stronghold-gym.orange-plum-1707.chatgpt.site/#lab)，覆盖朝向、升本、联防和装备四个局面。每个动作都附有复验命令。

### 用 Python 策略跑 Rust 环境

```sh
uv run --no-sync python scripts/native_workflow.py audit --offline
uv run --no-sync python scripts/native_workflow.py probe --scope prep --games 4
```

从[示例策略](examples/native_prep.py)开始，每步读取本席可见状态，返回买牌、装备、调位或准备动作。支持四席首轮准备，第一季可继续检查到第二轮。完整对局仍使用冻结裁判。[适用范围、复验与跟进上游](docs/native-workflow.md)。

### 战斗模拟性能

| R13 战场 | 上游 Node.js | Gym Rust | 吞吐倍率 |
| --- | ---: | ---: | ---: |
| [单核混合组 · 第一季裁判 f25db976](docs/ai-gym.md#单核战斗) | 14,657 tick/s | 73,045 tick/s | **4.98×** |
| [4 线程高密度 · 上游 2d5f166a](docs/BATTLE_BENCHMARK.md) | 6.61 场/s | 31.48 场/s | **4.76×** |

两组均从建场计时到结算，使用相同的战场初值与线程预算，核对终止 tick、随机数终态与结算结果。[整体对局性能](docs/ai-gym.md#整局运行)　·　[模拟覆盖范围](research/v7/COVERAGE.md)

---

[上游裁判与单人、四席版本](docs/ai-gym.md#高保真模拟)　·　[致谢与来源](docs/START.md#致谢与来源)　·　[贡献指南](CONTRIBUTING.md)

[GPL-3.0-or-later](LICENSE)　·　非官方同人研究项目，游戏相关权利归原权利人所有。[第三方声明](THIRD_PARTY_NOTICES.md)
