<p align="center">
  <a href="https://stronghold-gym.orange-plum-1707.chatgpt.site/"><img src="arena/cover.svg" width="100%" alt="Stronghold Gym · AI benchmark for strategy and cooperation"></a>
</p>

<h3 align="center">卫戍协议的离线 AI 训练环境与可复现实验平台</h3>
<p align="center">
  <a href="https://stronghold-gym.orange-plum-1707.chatgpt.site/"><b>公开榜单</b></a>　·　
  <a href="https://stronghold-gym.orange-plum-1707.chatgpt.site/#lab"><b>在线挑战</b></a>　·　
  <a href="docs/START.md">快速开始</a>　·　
  <a href="arena/README.md">评测协议</a>　·　
  <a href="https://github.com/PINKCONCRETE/stronghold-gym/releases">Releases</a>　·　
  <a href="arena/README.md#english">English</a>
</p>

---

**Stronghold Gym** 为《明日方舟》卫戍协议提供固定版本的无头模拟器、强化学习接口与逐步复验工具。用同一局面比较一次转向，或让四个独立策略协作打完整局。CPU 即可开始。

### 从一道题开始

角峰保持原位，灰喉只改变朝向。第 2 回合，本席在这一波打出了多少伤害？

| 朝左 | 朝上 | 朝下 | [查看局面与复验命令](https://stronghold-gym.orange-plum-1707.chatgpt.site/#lab) |
| ---: | ---: | ---: | :--- |
| 11,039.6 | **16,574** | **16,574** | 同一局面，朝上比朝左多 5,534.4 |

### 进入评测场

| 赛道 | 观测指标 | 入口 |
| --- | --- | --- |
| 单人挑战 | 主 Boss、隐秘核心、击杀时间与生效层数 | [分版本结果](https://stronghold-gym.orange-plum-1707.chatgpt.site/#solo) |
| 四人协作 | 团队通关、全员到场、全员通关 | [四席对照](https://stronghold-gym.orange-plum-1707.chatgpt.site/#ranking) |
| 播报榜 | 同局伤害占比、有竞争的独占第一 | [轮换座位对比](https://stronghold-gym.orange-plum-1707.chatgpt.site/#broadcast) |
| Open 32 | 四席自控，32 个固定开局，逐步复放 | [提交自己的策略](arena/README.md) |

### 写下第一个策略

```sh
git clone --recurse-submodules https://github.com/PINKCONCRETE/stronghold-gym.git
cd stronghold-gym
```

按[安装指南](docs/START.md)准备环境。在 [agent.py](arena/agent.py) 实现 `act(obs)`，返回动作、目标和方向三个整数。先跑一局，再提交完整记录。

```sh
uv run --no-sync python arena/team.py --policy custom --smoke --out runs/first.jsonl
```

[训练与回放](docs/START.md#训练一局并复放)　·　[模拟器覆盖](research/v7/STATUS.md)　·　[性能报告](research/v7/PERFORMANCE.md)　·　[贡献指南](CONTRIBUTING.md)

---

**研究预览**　完整对局使用固定版 [Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol) 裁判。各项目复测按版本与模式分组。详见[复验说明](arena/README.md)与[致谢](docs/START.md#致谢与来源)。

[GPL-3.0-or-later](LICENSE)　·　非官方同人研究项目，与游戏官方无关。游戏相关权利归原权利人所有。[第三方声明](THIRD_PARTY_NOTICES.md)
