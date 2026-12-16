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

### 如果只改一次朝向

让角峰保持原位，把灰喉从朝左改成朝上。第二回合，这一波能打出多少伤害？[打开在线挑战](https://stronghold-gym.orange-plum-1707.chatgpt.site/#lab)，再把动作带回本地逐步复验。网页提供 4 个固定局面和 22 个预先结算的选择，单题不计入排名。

### 同一批战斗，快了多少

| 第 13 回合混合场景 | V7.4 基线 | V7.5 通用构建 | V7.5 本机优化 |
| --- | ---: | ---: | ---: |
| 战斗吞吐（场/秒） | 10.12 | 30.08 | **38.54** |
| 相对基线 | 1.00× | 2.97× | **3.81×** |

[本机测量与复验](research/v7/PERFORMANCE.md#固定属性位置后的安装版)　i7-13650HX，4 线程，10 轮交错测试。从构造战场计时到返回结算。Rust 支持批量模拟，策略推理可用 CUDA。完整对局由固定版本的 Node 裁判结算，训练速度取决于环境、策略和更新开销。

### Open 32 四席挑战

用 32 个固定开局检验整支队伍。每个席位独立观察、独立决策。提交动作记录后，由维护者复放并审核，首批成绩待发布。

[四人协作](https://stronghold-gym.orange-plum-1707.chatgpt.site/#ranking)　·　[单人挑战](https://stronghold-gym.orange-plum-1707.chatgpt.site/#solo)　·　[播报榜](https://stronghold-gym.orange-plum-1707.chatgpt.site/#broadcast)　·　[击杀效率](https://stronghold-gym.orange-plum-1707.chatgpt.site/#efficiency)　·　[叠层](https://stronghold-gym.orange-plum-1707.chatgpt.site/#layers)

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

**研究预览**　完整对局使用固定版 [Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol) 裁判。评测按版本与模式分组。详见[复验说明](arena/README.md)与[致谢](docs/START.md#致谢与来源)。

[GPL-3.0-or-later](LICENSE)　·　非官方同人研究项目，与游戏官方无关。游戏相关权利归原权利人所有。[第三方声明](THIRD_PARTY_NOTICES.md)
