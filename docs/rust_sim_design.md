# Rust 精确战斗模拟器设计与首批对拍

2026-12-06。基准为 Stronghold Protocol v0.4.2，子模块 `41776f6cc7b644a809ea5133502fdd92b9baf5cc`，第三期下半 `act3autochess@V3_1_1`。本阶段交付一个可独立运行的 Rust 战场。R1、R2、R3 各有一个从真实波次表抽出的普通波，均与上游 Node 的 `Battle.step()` 逐 tick 一致。当前训练 worker 仍使用 Node。生产切换还需四席对局编排、完整内容和观测协议通过对拍。

## 引擎边界与测量口径

从 `server/match/match/combat.js` 的 `_normalOpts` 经 `new Battle(opts)` 进入战场。比赛层持有种子、座次、编队、装备、波次与跨战场的共享状态。战场层拿到一场的初值、路线、内容和时限，负责推进和结算。回到比赛层后才决定下一席或下一回合。将这个边界作为第一条移植接缝可以直接对照同一输入，也能区分战斗吞吐与环境步吞吐。

下表行数取自该 SHA 的源码物理行，含注释和空行。路径相对 `server/sim/`，另有注明者除外。全 `server/` 下 JS/TS 共 589 文件、125,541 行，`sim/` 占 381 文件、75,417 行，其中 `content/` 占 334 文件、63,866 行。目录小计包含子目录。热点来自既有单核 Node R13 CPU profile，跨文件归组。未单列的模块没有独立采样数字。

| 边界 | 主要 JS 文件与行数 | 调用方向与对拍重点 | R13 CPU |
|---|---|---|---:|
| tick 与时钟 | `Battle.js` 225，`battle/lifecycle.js` 272，`constants.js` 271 | 构造、部署、推进、超时、结果。时间由 tick 数乘 dt；阶段内强制结束延迟到退出该阶段 | 未单列 |
| 实体、阵营与部署 | `units.js` 283，`body.js` 173，`battle/players.js` 295，`deploy.js` 311、`summons.js` 147（后两者在 `battle/`） | 创建 → 部署 → 撤退或重部署；可见 id、部署次序、死亡实体和召唤物的保留影响仇恨与结算 | 未单列 |
| 寻路、地图移动 | `grid.js` 585，`groundPaths.js` 43，`fear.js` 236，`battle/displacement.js` 218 | 出生时编译路线，敌人 AI 每 tick 移动；SPFA 邻居顺序、等距偏好、平滑、障碍失效、越界与最后一步接触 | 4.5% |
| 索敌与阻挡 | `ai.js` 1,079，`targeting.js` 271，`battle/queries.js` 375，`battle/blocking.js` 145 | 攻击意图先锁目标，敌人移动后建立索引，友方再寻敌。阻挡权重、范围边界、目标并列和插入顺序决定结果 | 10.4% |
| 攻击与生命 | `attack.js` 87，`attack/` 9 文件 889 行，`battle/combat.js` 105 | 普攻与投射物进入命中、减伤、扣血、击杀；保底伤害、攻击前摇、扣血前后发出的事件都影响后续动作 | 未单列 |
| buff 与属性 | `buffs.js` 236，`battle/status.js` 351 | 增删、叠层与过期后重算有效属性；保持乘加顺序、HP 比例和同 tick 内缓存失效点 | 11.9% |
| 技能、职业与 kit | `skills.js` 675，`professions.js` 730，`content/index.js` 409，`content/generic.js` 469，`content/kits/index.js` 518 | 客户端数据和手写 kit 安装回调，技能机负责充能、触发与持续时间；死亡后保留的状态、同帧 SP 与退场顺序需单测 | kit 7.3% |
| 事件、钩子与计时器 | `battle/hooks.js` 224，`battle/events.js` 179 | emit 同步嵌套，回调可以增删监听、取消传播或追加目标。定时器按 due 和注册序排队 | hooks 6.0% |
| 投射物 | `projectiles.js` 92，`attack/hit.js` 115 | 攻击创建投射物，友方更新后推进并命中；飞行中目标死亡、多弹同帧命中和递归触发需要固定顺序 | 未单列 |
| 波次与刷怪 | `../match/waves.js` 675，`battle/spawns.js` 227，`content/enemies.js` 408，`content/enemies/` 12 文件 5,115 行 | 比赛抽地图、阵营、替换敌人与数量，再按时间和序号刷入战场；区分未出生、漏过和运行时召唤 | 未单列 |
| Boss 与联防 | `content/bosses.js` 1,384，`content/regulation-bosses.js` 805，`content/enemies/leaders.js` 846，`battle/leaderHits.js` 67 | 引擎在 tick 末同步共享血池；形态、部件、其他战场同时命中和场间 HP/SP 继承需要按席次回放 | 未单列 |
| 地形与装置 | `battle/tiles.js` 221，`content/devices.js` 637，`content/saltCannon.js` 262 | 格子触发与内容钩子可改变属性或导航；M12 加速在 tick 末生效，离格后效果仍在 | 未单列 |
| RNG、数学、数据与快照 | `rng.js` 61，`detmath.js` 266，`simdata.js` 913，`spec.js` 504，`snapshot.js` 260 | 运行时归一化规则表，派生独立随机流。归档保存原始 RNG 位与精确时间；展示用快照有舍入 | 未单列 |

原 profile 另有 GC 2.6%，上述已归组项合计 42.7%。R13 每战分配约 37 MiB，`Object.assign` 占分配的 22.7%。既有 v4 worker 的每个决策步约 11.6 ms，战斗 58.6%、编码 14.1%、快照 11.7%、IPC 与 JSON 约 3.4%。历史普通样本单核 R1–R3 为 84 战/秒，R7–R9 为 39.2，R12–R13 为 17.1，R14 为 15.2，R15 为 4.1。它们采用不同阵容/回合分布。v0.4.2 四席重测使用 seed 100 预热，101–103 共 655 步，两条路径的每次决策相等。基线 **91.05**、训练 worker **104.33 环境步/秒**，只累计 `env.step` 时间。复现命令为 `uv run pytest -q -s tests/test_tactical_throughput.py`。[原四席测量方法](tactical_worker_throughput.md)

### 干员 kit 的移植工作量

`content/kits/ops/` 有 273 个 JS 文件、39,188 行，共用 `content/kits/shared/` 的 11 个文件、1,672 行。这是跨规程的手写实现。v0.4.2 下半在绑定当期数据后的 **359/359 个可选技能、142/142 个默认技能**是另一种计数单位。两者都不能当作 Rust 完成率。

| 移植队列 | 文件数 | 分类依据与入口 |
|---|---:|---|
| 纯数值 | 2 | 只使用已检查的数值、数据投影与声明式构造器，无显式回调命中。包括 `chess_char_1_02-yak.js` 和 `ver-glassb.js`；本切片取角峰二技能。 |
| 简单钩子或待展开的 helper | 39 | 未命中状态机规则，有回调或白名单外 helper。先查共享 helper 的展开行为，再移植单次命中、受击、部署等事件。候选包括 `chess_char_1_05-vigna.js`、`chess_char_1_08-texas.js`。 |
| 复杂或有状态 | 232 | 包含单位持久状态、定时器、光环、生成/重部署、显式集合或至少三种直接注册的事件。先实现共用事件、召唤与生命周期，再按当前回合实际抽到的敌人和常用阵容补专属状态机。 |

这是可重复的源码筛选。静态匹配会将使用单个有状态 helper 的短 kit 归入复杂组，间接调用也可能隐藏状态。实施时用注册记录和每个技能的触发轨迹复核分类。可用 `uv run python crates/ash-sim/kit_inventory.py --list` 打印每个文件及其分组。

## 已落地的切片

`ash-sim` 的 `data.rs` 在初始化时校验子模块 SHA 和版本，直接读取 config、chess、enemies、waves、factions、stages。随后 `waves.rs` 从 seed 抽地图、构造阵营日程、选择普通和精英敌人，并按上游的 binary32 中间量替换数量。`grid.rs` 为这条干燥、静态、单入口地面路线反向建场，并按行列顺序做 Bresenham 直线平滑和对角检查。波次与路线在战场外准备，每场独立持有动态状态。Rust 战斗和基准均可在没有 Node 进程的情况下运行。

三个输入分别是 `mode_single_5` 的 R1、R2、R3，抽得 M12。阵容为非金角峰 S2（`chess_char_1_06_a`），行 9 列 8，朝右，无装备，未激活羁绊。三种敌人是 `enemy_1007_slime`、`enemy_1071_dftman` 和 `enemy_1010_demon`。阵容是指定的战场输入，波次和地图由两端分别从 seed 导出。CLI 可传入其他 uint32 seed，检查实际抽到的地图与敌人组合，超出实现范围会报出地图 ID 或敌人 ID。切片没有模拟商店购买或从 R1 连续经营到 R3。

每次 `battle.rs` 的 `step` 都推进一个 1/30 秒 tick，执行刷怪、回费、攻击意图、移动与阻挡、攻防结算、技能与地形效果、时间和终局检查。普通攻击按上游浮点顺序扣血，天赋和技能作用于有效属性，最大生命变化时按比例调整当前生命。R2 的首次移植曾在第 601 tick 出现位置分歧。对齐 tick 末的加速格处理和离格后的 buff 生命周期后，该 tick 及后续轨迹一致。R3 实际触发超时结算。

对拍器运行上游带默认内容的 `Battle`，Rust 进程只接受回合号。每 tick 以固定字段投影记录时间、RNG 状态、DP、完整待刷列表、敌人 id/位置/路点/阻挡/前摇/移速效果、单位 HP/CD/累计伤害与攻击时刻、技能 SP/充能/激活/剩余时间、buff 键、击杀及漏怪顺序。终局再比结算时间、结算人数、归属击杀、完美通关标记、伤害、承伤与带出的 HP/SP。所有浮点字段编码为 16 位十六进制原始位模式，键排序后对每 tick 的 JSON 求 SHA-256，再依次拼接二进制摘要求整场 SHA-256。测试同时检查双方终止 tick 和三个已钉住的整场摘要。分歧打印场景、seed、首个 tick、字段路径和双方值。投射物、复杂事件队列和共享 Boss 等状态须在对应模块落地时加入投影。

| 场景 | seed | tick | 结局（击杀 / 漏怪） | 每 tick 对拍 | 全轨迹 SHA-256 |
|---|---:|---:|---|---|---|
| R1 | 67 | 1,374 | cleared，5 / 0 | 一致 | `5fe1d9d52ac3f51bca335c02916c48ccd2014760276f8e68f547be4ce314c1a6` |
| R2 | 43 | 2,076 | cleared，6 / 4 | 一致 | `f25cc1321519bdeb0fb1f4998b834d2027ff18fc253fe9e4dfb75fcd47f8c859` |
| R3 | 362 | 3,300 | timeout，2 / 5 | 一致 | `7a7bc8ad20e900ef90ecaadc48ad0403da5e63ca5de1f4ff025fd84f2b662b62` |

另用 R1 seed 382、R2 seed 603、R3 seed 1016 复跑，三者分别抽中相同受支持输入，每 tick 一致，RNG 状态随 seed 改变。命令示例为 `node crates/ash-sim/oracle.mjs check ./target/release/ash-sim.exe 2 603`。R1 seed 1 抽中 M06，Rust 报 `unsupported stage act3autochess_m06`。

`rng.rs` 用 u32 回绕重现 mulberry32 的加法、移位和 `Math.imul`，盐使用 UTF-16 code units。建流时才应用零种子替代值；复制保留内部零状态。四个 seed 每个连续取 1,024 次，比较下一状态和返回的 binary64，还检查非 BMP 盐、零状态复制、空集合、零权重、shuffle、range 和 chance。战场派生盐为 `n:<round>:0`，波次另有独立子流。

数值遵守 JS 分步运算，采用 f64、正确舍入的十进制解析与 sqrt，禁用重排、快速数学和显式融合乘加。时钟始终计算 `tick * dt`。严格保留上游特定的 f32 舍入和 half-even，也保留阶段内的 epsilon 判定。当前坐标范围内的 hypot 按 `sqrt(dx*dx + dy*dy)` 实现。后续飞行/位移和 Boss 几何将逐式移植 `detmath.js` 的缩放 hypot、double-double powi、fdlibm sin/cos/atan2，并在 Linux/Windows 两端加入临界点、象限、负零和极值的位级语料后开放这些路径。

## 扩展为训练后端

1. **数据与实体。** 规则加载后解析字符串为紧凑 ID，将静态属性、技能参数、地图、目标流场按版本共享。每个环境独占实体池和阶段草稿区。当前切片用预留容量的顺序 `Vec<Enemy>`，tick 内不分配。扩展后以稳定槽位加代数来验证句柄，按出生序另存可见 id 列表；阶段结束时整理活动列表。将经常一起扫描的位置、HP、阵营、状态位与路点改为 SoA，冷门 kit 状态按种类另池分配。禁止依据哈希表迭代顺序决定目标或事件先后。
2. **技能分发。** 对能共用的数值效果使用类型化参数。对主动技能、敌人特性和装置使用 `KitId` / `HandlerKind` 枚举与静态 `match`，可检查事件覆盖并在常见分支内联。每实例一个 trait object 会多一次间接调用，还使归档和差异定位依赖具体类型。将占空间大的状态拆至对应的池，避免最大枚举成员放大所有实体。
3. **事件语义。** 每场按事件类型保存有序订阅。优先级降序、同优先级按注册次序；每个嵌套层复用一份待调用句柄快照，移除立即可见，新增从下一次 emit 生效。按上游在调用后处理 once 与停止传播。owner 退场、撤销、深度上限、同帧二次伤害均要对拍。定时器按 (due, seq) 处理，重复定时器单 tick 最多补发八次。同步伤害回调必须在调用点修改上下文，不能一律延迟到 tick 末。
4. **时序与共享池。** 完整顺序为部署、定时器、刷怪、DP、buff、友方攻击意图、敌人、压缩与重建索引、友方技能/攻击、攻速事件、投射物、重部署、Boss 同步、tick 钩子、释放、推进时钟与结局检查。跨战场的共享 Boss 放在同一个 match 内按上游顺序推进；只有独立比赛可以任意调度。
5. **CPU 批量接口。** 计划提供 `reset_batch(seeds)` 和 `step_batch(env_ids, actions, output)`，一次推进 N 个独立环境到下一合法决策点。输出按请求索引写入连续的 `uint8[N,20303]` tactical 帧，保留原 mask 布局；另给 seat、reward、done 等连续列。surrogate 独立组织 `uint8[M,9790]`。Python 传入有界、连续且布局匹配的 NumPy 或 CPU Torch 缓冲区；Rust 借用缓冲区、释放 GIL、返回前结束借用。既有字节格式中的未对齐字段按偏移显式解码。直接消费字节缓冲时 CPU 端可零拷贝，解包成网络所需 dtype 仍要计费。
6. **多核。** 每场内部串行推进，同一时刻由一个线程独占。Rayon 固定大小线程池在环境间窃取工作，R15 的长尾不会锁定下一批的固定分区。每场独立 RNG，汇总按 env id 写回，按席应用动作；线程数、完成先后不应改变逐场轨迹。基准记录线程数、tick 总数和每回合耗时。阶段 1 的 bench 已使用这条并行路径。[Rayon 线程池与调度](https://docs.rs/rayon/latest/rayon/struct.ThreadPool.html)
7. **GPU 推理。** 在 Linux 训练机上分别形成策略和 surrogate 两类批次，按模型、形状和最大等候时间归并。CPU 线程填一组页锁定缓冲区，拷贝流异步传上一组，计算流在事件就绪后推理，下一批 CPU 同时推进。动作与 env id 关联，回送完成后才释放缓冲区；相邻决策有因果依赖的同席不能提前推进。固定批尺寸按桶预热并捕获 CUDA Graph，重放使用稳定设备地址。尾批可掩码填充或走 eager，分别记录等待、H2D、推理、D2H 和 CPU 时间。精确战斗用 Rust；surrogate 预测的样本带模型与规则标识，按回合抽样送精确分支审计。既有 fast_8m 的约 98,524 战/秒是模型吞吐；上线要测采样、排队及整个 PPO 闭环。[PyTorch CUDA 异步执行与 Graph](https://docs.pytorch.org/docs/2.15/notes/cuda.html)
8. **版本门槛。** 提升级联检查 gitlink、原始规程内容指纹、观测布局、技能覆盖、决策点规则与状态哈希。上下半共享游戏版本命名体系，`cs` 与 SHA 才能区分同 ID 的修订。本次下半 `cs` 为 `631f4269ae740075b8593c0fd719caeb22384c2cf00d483b75c8559b07ccf5e9`。保留旧、新的 Node 基线以解释第一处分歧，定位变更后更新 Rust 并重走每 tick 与终局门槛。只在已解释差异后更新 golden。旧分片、旧评估凭据、旧 checkpoint 的错误应标明缺失字段或记录值与期望值。每个迁移批次有效果触发、边界和交互语料，然后才向训练入口开放。

## 路线与验收

| 阶段 | 交付及正确性验收 | 吞吐口径与目标 |
|---|---|---|
| 0，本次 | v0.4.2 指针、规程/分片检查、重新钉住的四个决策点、R14 矩兽与编码回归 | v0.4.2 四席训练 worker 已测 104.33 步/秒 |
| 1，本次 | 三场从真实规则生成的普通波，RNG 和每 tick 原始位比对，零分歧；独立 Rust / Node 基准 | 见下方同输入实测 |
| 2，普通波覆盖 | 补全地形、动态障碍、飞行/多段路、远程/治疗/退场、公共 hooks 与简单 kit；覆盖所有 R1–R3 可抽波次及 R4–R9 代表组合。固定种子矩阵、每种机制至少一条有效触发轨迹 | 以同样混合语料重测；工程目标单线程 ≥2× Node，14 线程 ≥4× Rust 单线程 |
| 3，后期与内容 | R12–R15、召唤/投射物/装备/盟约、联防继承、R14 共享血池与 R15 隐藏 Boss；逐 kit/技能逐个激活，交叉场景比对事件顺序、逐 tick 和每席终局。显式登记缺口 | 重测每个回合；目标最慢回合单线程 ≥1.5× 同场 Node，四席需同时过原有决策点 |
| 4，Rust 对局与绑定 | 将商店、动作校验、合法掩码、四席时序和观测直接接入批量训练 API；同决策前缀逐步比较观测字节、seat、reward、done、info；1 与多线程输出相同 | 以阶段 0 的相同四席脚本验收，目标 ≥209 步/秒，再测真实策略闭环与 p95 |
| 5，GPU | 在 B200 Linux 比较 eager 与 CUDA Graph、两种批尺寸和精确抽检率；给出生成数据率、队列延迟、设备利用率与 surrogate 按回合误差 | 既有 8×B200 混合训练 1,654 决策步/秒。首轮实验目标 1,900–2,200，需同采样配置实测 |

阶段 2 的优先用例是远程弹道和动态阻挡，阶段 3 从单席 R14 矩兽扩到双战场共血池。当前单席 Node 夹具在新数据下是 67.300 模拟秒、2,019 tick、13 击杀。原封存 spec 的一格阻挡覆盖会复现 63.033 秒、12 击杀。后续 Rust 后期基准应使用刷新后的输入。下一项机器选择是是否在 B200 Linux 上开发批量绑定与 GPU 流水线。

### Windows GNU 的 Python 绑定实测

在仓库外的临时 `cdylib` crate 中，以 path dependency 引入本仓库的 `crates/ash-sim`。用 PyO3 的 `#[pyfunction]` 导出 `first_draw(seed: u32) -> u32`，函数体直接调用 `ash_sim::rng::Rng::new(seed).next_u32()`，并在 `#[pymodule]` 中用 `wrap_pyfunction!` 注册。以下组合在本机完成构建、安装和 import。

| 项目 | 实测值 |
|---|---|
| 工具链 | Rust 1.100.1，`x86_64-pc-windows-gnu`，maturin 1.16.0 |
| crate 配置 | `[lib]` 下 `crate-type = ["cdylib"]`，依赖 `pyo3 = { version = "=0.27.2", features = ["extension-module"] }` |
| 解释器 | uv 的 CPython 3.11.18 AMD64，基础安装含 `libs/python311.lib` |
| 构建 | 从绑定 crate 目录运行 `uvx maturin@1.16.0 build --release --interpreter <python.exe> --target x86_64-pc-windows-gnu --out wheels`，cargo 所在目录加入 PATH |
| 检查 | 将生成的 `cp311-cp311-win_amd64.whl` 用 `uv pip install --python <python.exe> --target installed <wheel>` 安装到临时目录，以独立进程将该目录加入 `sys.path`，import 后 `first_draw(1)` 等于 2693262067 |

这条路径使用 GNU 工具链，无需安装 MSVC。另试 PyO3 0.30.1，默认 PATH 缺少 `dlltool.exe`，将 rustup 的 `bin/self-contained` 加入 PATH 后，dlltool 调用汇编器仍失败。完整环境绑定尚需验证缓冲区所有权、释放 GIL 和多线程回收。当前 Cargo workspace 只依赖模拟器和基准实际使用的库。

## 基准复现

Windows i7-13650HX（14 物理核，20 逻辑线程），Node v26.13.1，Rust 1.100.1，`x86_64-pc-windows-gnu`。在仓库根目录运行以下命令。若 cargo 未在 PATH 中，PowerShell 可用 `& "$env:USERPROFILE/.cargo/bin/cargo" build --release`。

```powershell
cargo build --release --locked
node crates/ash-sim/oracle.mjs check ./target/release/ash-sim.exe
node crates/ash-sim/oracle.mjs bench 1 256
./target/release/ash-sim.exe bench 1 12000 1
./target/release/ash-sim.exe bench 1 60000 14
cargo test --locked
```

将回合参数 1 换成 2、3 即可复跑其他场景。每种配置各三次，轮换执行顺序，取三个战/秒数值的中位数。Node 每轮预热 12 战，Rust 每个线程预热两战的工作量。测量包括创建和运行战场至终局，校验总 tick；不包括启动进程、读 JSON、抽波、序列化轨迹、诊断 SHA 或 GPU。Node 每战创建通用 Battle 和网格、安装默认内容，Rust 复用预计算的静态路线和规则，只执行此切片所需的机制。该差异也是这个用例速度差的一部分；后期完整引擎须另测。

| 普通波 | Node 单线程，战/秒 | Rust 单线程，战/秒 | Rust 14 线程，战/秒 | Rust 单线程 / Node | Rust 14 / 1 线程 |
|---|---:|---:|---:|---:|---:|
| R1 | 394.11 | 30,979.19 | 218,930.08 | 78.61× | 7.07× |
| R2 | 170.92 | 14,510.63 | 99,316.50 | 84.90× | 6.84× |
| R3 | 133.98 | 9,277.11 | 69,295.12 | 69.24× | 7.47× |

14 线程三次实测的范围分别为 R1 的 169,115–255,009、R2 的 93,183–110,570、R3 的 63,797–73,820 战/秒。样本复用同一份静态数据，未绑定 CPU 亲和性；完整后端的内容规模、缓存行为和波次混合均会改变这些数字。
