# 用 Rust 跑策略实验

在项目根目录执行下列命令。先按[安装说明](START.md#快速开始)准备 Python 3.11+、Node.js 22.15+ 和两个规则子模块，再安装支持 Rust 2024 的稳定工具链。使用 Git 克隆，保留提交记录。构建时用 Node.js 读取规则、编译本地静态表。策略运行时由 Python 直接调用 Rust。上游裁判只在另行运行的对照测试中执行。

[最近一次首轮复验](native-bonds.md)中，1,024 个公开开局都走到了 R2 准备。换一组动作仍可能触发未支持的效果。此前的覆盖范围与阻塞点见[首阶干员复验](native-operators.md)和[首轮战斗记录](native-field-parity.md)。

## 先选范围

| 功能 | 第一季 `season01` | 开发版 `preview` |
| --- | --- | --- |
| 规则提交 | [f25db976](https://github.com/sganggs/Stronghold-Protocol/tree/f25db97670dc3562e12d36600449f99dc8d8e020) | [9a1ffcc4](https://github.com/sganggs/Stronghold-Protocol/tree/9a1ffcc4aa0de0067794478abfefd9653a1b6f4b) |
| 四席选策略、首轮准备至全员就绪 | `--scope prep` | `--scope prep` |
| 普通战、协防、扣血、进入第二轮准备 | `--scope r2`，按已实现机制运行 | 等待新版战斗时序核验 |
| 任意整局、通关率 | 尚未开放 | 尚未开放 |

新策略优先接入已验证的 Rust 环境。整局基准仍可独立调用[冻结裁判](../arena/README.md)，报告时注明后端和规则提交。原生入口遇到未实现的动作、技能或回合会记录原因并以非零状态退出，绝不在局中切换引擎。

## 跑一个例子

```sh
uv run --no-sync python scripts/native_workflow.py audit --offline
uv run --no-sync python scripts/native_workflow.py probe --scope prep --start 97330 --games 4
uv run --no-sync python scripts/native_workflow.py probe --scope r2 --start 97330 --games 2
```

[示例策略](../examples/native_prep.py)按座位各建一个实例，买下第一张能付得起的干员并留在后备，然后准备。它用来检查四名玩家的输入、出牌和结算。每次运行都构建并直接加载对应的扩展，读取扩展自报的规则版本，避免误用环境中安装的旧包。首次构建需要下载 Cargo 依赖。已有缓存后可加 `--offline`。

`runs/native/<时间>/` 中的 `manifest.json` 记录 Gym 提交、工作区是否有改动、规则提交、编译产物和策略的 SHA-256、座位和开局范围。`episodes.jsonl` 逐局写入已接受动作、卡住的阶段与原因。`summary.json` 汇总运行到指定位置的局数和失败类型。指定 `--output` 时请给一个新目录，已有结果不会被覆盖。此流程只跑对局的前段，`score` 始终为空。

## 接入自己的 Python 策略

将 `--policy` 指向可信的 Python 文件，提供 `make_policy(seat)`，返回一个接收当前座位可见状态、输出一个动作的函数。每次行动后重新读取观测。程序只给策略传入 `prep_view(seat)` 的 JSON 内容。局内随机数、完整共享库存、其他玩家手牌、内部回调及未来商店都不会随观测传入。策略和环境同进程运行，这个接口不隔离恶意代码。

- `shop.slots` 给出价格及已售状态。按槽号买入，如 `{"t":"g.buy","slot":0}`。也可用 `g.refresh`、`g.levelUp`、`g.freeze`。
- 购买或领取的普通干员凑够晋升所需张数时，先查看 `shop.rewardOffer`。它的 `slots` 只列当前能看见的选项，`queued` 是后面还有几次选择。用 `{"t":"g.reward","idx":0}` 选第一张，再读一次观测。复奏的首次晋升可以连续领取两次。直接准备会放弃未选奖励。
- 操作手里的牌时按实例 `uid` 寻址。同名干员各自有装备、位置和朝向。出售或销毁用 `g.sell`、`g.destroy`，装备使用 `g.equip` 和 `itemUid`、`targetUid`。
- 普通战场为 4 行 9 列。按 `tiles` 与地格类型选择有效格，给 `g.move` 传入 `uid`、`to` 和 `dir`。例如 `{"t":"g.move","uid":1,"to":{"area":"board","row":9,"col":3},"dir":"RIGHT"}`。撤回暂只支持手中第一个空位，目标为 `{"area":"hand","idx":空位索引}`。
- 完成操作后返回 `{"t":"g.ready","ready":true}`。四席准备阶段共用 128 步保护上限。程序拒绝对非当前座位的读写。支持的动作范围见[入口](../crates/ash-sim/src/opening_policy.rs)。

## 跟进上游

每次启动新版实验、升级规则或准备发布时，先检查上游的 `dev` 分支。两个版本的游戏数据都叫 `act3autochess@V3_1_1`，只看版本名会漏掉卡池、动作时序等变化。

```sh
uv run --no-sync python scripts/native_workflow.py audit --online
git clone --branch dev https://github.com/sganggs/Stronghold-Protocol.git ../protocol-dev
uv run --no-sync python scripts/native_workflow.py audit --upstream ../protocol-dev --online
```

1. 在线核对只读取远端分支指向。离线时 `freshness=not_checked`。传入另一个干净的上游仓库可列出它相对于第一季在 `data/`、`server/`、`shared/` 下变化的路径，并细分干员、敌人、召唤物、经济和模式。返回 `update_required` 或本地提交不符时先审查变更，命令不会改动任何仓库。
2. 单独更新[预览提交](../crates/ash-sim/rules/preview.rev)，核实规则目录与指纹。按变化补差分用例。预览构建写入 `target/preview`，保持已安装的原生扩展、第一季子模块及榜单不变。
3. 运行 `uv run --no-sync python scripts/native_workflow.py probe --track preview --upstream ../protocol-dev --games 4`。默认联网确认提交。要复验审过的历史版本，可用锁定提交的单独检出和 `--offline`。
4. 依次复核开局、准备、普通战、协防、结算、跨轮和整局。准备阶段检查每席可见手牌、装备、朝向、商店、金币与全局库存。战斗检查效果触发、抽样帧、结束帧、随机状态与结果。新增可用范围时同时修改入口、审计和文档。发布新赛季要单独审查榜单兼容性。

## 重跑差分测试

```sh
cargo test --locked -p ash-sim
uv run --no-sync python scripts/v7/install_native.py
ASH_PREP_ORACLE=1 uv run --no-sync python -m pytest -s tests/sim_mechanics/test_native_prep.py tests/test_native_workflow.py
```

PowerShell 先设置 `$env:ASH_PREP_ORACLE='1'`，再执行最后一行从 `uv` 开始的部分。CI 同样开启该检查。参照进程从固定规则独立开局，接收动作记录，校验结果不会传回策略。使用 97330–97393 的 64 个开局，准备测试轮换两组策略，开启赠卡的座位也在检查范围内。跨轮测试固定每席买一张并留在后备，单独列出受阻开局。任何新增的阻塞原因都需要排查。部署干员的战斗由 [Rust 战场测试](../crates/ash-sim/tests)另外覆盖。

同一组测试还会复放一次复奏晋升。开局 97337 的首席第 1 回合买 0、2 号槽，留在后备。第 2 回合买 1 号槽，深靛晋升后出现两次三选一。测试遍历 9 种选法，再检查场上有一张或两张深靛时的落点与朝向。每一步都对比可见观测的字节、库存、商店随机状态和花费，并检查读档后能继续领取，卖掉精锐后能返还三张普通干员。已支持不带装备与额外特效的普通晋升和免费干员奖励。遇到装备回收、召唤物、额外晋升效果或不支持的获得效果，入口会明确报错。

另用开局 97330 轮换第二席的八种指令，逐席对照准备时可见的手牌、装备、商店与资金，核对第二轮的公共卡池和首席的完整观测字节。首轮赠卡只发一次。第三轮才发的随机装备等到触发回合再处理。未实现的效果到期时仍会报错。测试见 [test_native_prep.py](../tests/sim_mechanics/test_native_prep.py)。

第二回合经营有四组独立回放。97330 检查叙拉古的首次刷新返金，97371 和 97373 检查灵巧已开启且没有首刷奖励时能连续刷新。97340 检查获得干员时的随机装备和本人盟约加层。97393 和 97522 检查领奖时按当前商店等级增加的炎层数。抽装备还会核对发奖所用的随机数状态。只支持等概率装备池和有空位的普通发放，涉及带权抽取、合成和溢出会停在触发动作。

97393 也用来检查干员复奏的刷新特质。第三次刷新之后才领到她，下一次刷新就是她本回合看到的第一次。先在后备区触发，读档后上场再刷新，核对次数仍然接续。普通和精锐的层数取自规则表。这里统计的是干员各自的刷新次数，复奏指令的首晋双奖励另有测试。

当前[已知差异](mechanics_diff_audit.md)列出仍需核实的机制。用准备通过率或可解析的战场比例判断移植覆盖面，通关率只能从实际打完的对局统计。
