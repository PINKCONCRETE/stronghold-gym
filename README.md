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

**Stronghold Gym** 提供离线训练环境和四席评测工具。在 Python 里写一个决策函数，四个席位各自读取观测，打完一局。评测器保存每一步动作，用同一版裁判就能重放。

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

### 战斗模拟性能

| 场景 | V7.4（场/秒） | V7.5（场/秒） | 相对吞吐 |
| --- | ---: | ---: | ---: |
| 第 1 回合 · 开局 | 515.28 | 1,338.61 | 2.60× |
| 第 13 回合 · 混合 | 10.12 | 30.08 | **2.97×** |
| 第 13 回合 · 高密度 | 9.37 | 27.68 | 2.95× |

Rust 通用构建，i7-13650HX，4 线程。从战场构造计时到结算返回，取 10 轮交错测试的耗时中位数。[测量方法](research/v7/PERFORMANCE.md#固定属性位置后的安装版)　·　[原生模拟覆盖范围](research/v7/COVERAGE.md)

### 单步实验

第 2 回合，角峰不动，把灰喉从朝左换成朝上。这一波能多打多少伤害？[在网页上试一遍](https://stronghold-gym.orange-plum-1707.chatgpt.site/#lab)。朝向、升本、联防和装备四个局面共有 22 种可选动作，每项都附带复验命令。

---

完整对局使用 [Stronghold-Protocol](https://github.com/PINKCONCRETE/Stronghold-Protocol/tree/f25db97670dc3562e12d36600449f99dc8d8e020) 裁判。[致谢与来源](docs/START.md#致谢与来源)　·　[贡献指南](CONTRIBUTING.md)

[GPL-3.0-or-later](LICENSE)　·　非官方同人研究项目，游戏相关权利归原权利人所有。[第三方声明](THIRD_PARTY_NOTICES.md)
