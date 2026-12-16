# 第 13 回合高密度战斗 · 上游对照

同一份战场，四个线程各跑一场。每批四场，从战斗构造到结算返回，共测 12 轮。

| 实现 | 批耗时中位数 | 每秒战斗场次 | 相对吞吐 |
| --- | ---: | ---: | ---: |
| [sganggs/Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol/tree/2d5f166aa2a4bdd10f62f27d9a6ad7c91f196096) · Node.js | 604.70 ms | 6.61 | 1.00× |
| [Stronghold Gym](https://github.com/PINKCONCRETE/stronghold-gym/tree/1818abb1b19ef6233c780ee871f4d2e8f9caac59) · Rust | 127.05 ms | 31.48 | **4.76×** |

## 输入与边界

- [`r13-from-zero`](../research/v7/raw/v72/r13-from-zero/manifest.json)，战场种子 `1117291150`。每场从第 0 tick 推至第 6,560 tick。每次调用使用同一战场的四个独立副本。
- Windows x64，Intel Core i7-13650HX，逻辑 CPU 0、2、4、6。Node.js 26.13.1 使用 4 个常驻 Worker。Rust 使用通用 release 构建和 4 个工作线程。
- 双方各预热一批，随后每轮交换先后顺序。Node 从主线程派发任务计时到取回结果，Rust 从 Python 调用批处理接口计时到返回。输入已备好，进程启动、建池、读取存档、结果核验均在计时区间外。
- 每批核对战斗步数、随机数生成器终态和完整结算结果。该场景双方全部通过。每秒场次等于 4 除以批耗时中位数，倍率用未舍入的值计算。
- 测量范围仅为这场高密度战斗。完整对局还涉及商店、策略推理和回合结算，训练还包括数据采样与参数更新。

另测的四场景混合组里，`r13-variant` 有一处终局技力差异。`result.perPlayer.ai_3.unitsEnd[4].sp` 在上游为 35，冻结裁判为 16.1。混合组未通过一致性检查，本页只报告上表的单场景结果。[原生模拟覆盖范围](../research/v7/COVERAGE.md)

## 逐批计时

单位为秒。奇数轮先运行 Gym，偶数轮先运行上游。

| 轮次 | Stronghold-Protocol | Stronghold Gym |
| ---: | ---: | ---: |
| 1 | 0.833569500 | 0.118037900 |
| 2 | 0.643417300 | 0.126008200 |
| 3 | 0.646647900 | 0.137534400 |
| 4 | 0.651783500 | 0.132376800 |
| 5 | 0.632063300 | 0.126198600 |
| 6 | 0.610660300 | 0.125771600 |
| 7 | 0.587438800 | 0.123508600 |
| 8 | 0.598746500 | 0.129172500 |
| 9 | 0.576920100 | 0.129459700 |
| 10 | 0.565180600 | 0.128160700 |
| 11 | 0.567236600 | 0.127486800 |
| 12 | 0.554813000 | 0.126612100 |

## 复测

在仓库根目录运行。使用 Python 3.11、`psutil`、Rust 和 Node.js，构建时让 PyO3 指向运行评测的 Python。下列命令对应 Windows x64。

```sh
git clone https://github.com/sganggs/Stronghold-Protocol.git ../ash-upstream
git -C ../ash-upstream checkout --detach 2d5f166aa2a4bdd10f62f27d9a6ad7c91f196096
python -m pip install psutil
cargo build --locked --release -p ash-batch
```

将下面的代码保存为 `compare_upstream.py`。默认的[评测脚本](../scripts/v7/bench_panel.py)使用项目固定的裁判。这个适配器在临时目录中把 [Node 参照实现](../scripts/v7/bench_panel_oracle.mjs)切到上游指定提交，保留源码检查、计时和结算核验。仓库中的裁判与子模块保持原样。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import runpy
import sys

root = Path.cwd()
base = root / "scripts/v7"
upstream = Path(sys.argv.pop(1)).resolve(strict=True)
version = "2d5f166aa2a4bdd10f62f27d9a6ad7c91f196096"
sys.path.insert(0, str(base))
worker = (base / "bench_panel_oracle.mjs").read_text(encoding="utf-8")
worker = worker.replace("../../third_party/stronghold-protocol/", upstream.as_uri() + "/")
worker = worker.replace("'third_party/stronghold-protocol'", repr(upstream.as_posix()))
worker = worker.replace("assert.equal(revision,manifest.revision);",
                        f"assert.equal(revision,'{version}');")
runner = (base / "bench_panel.py").read_text(encoding="utf-8")
with TemporaryDirectory(dir=root) as tmp:
    js = Path(tmp) / "oracle.mjs"
    py = Path(tmp) / "run.py"
    js.write_text(worker, encoding="utf-8")
    py.write_text(runner.replace("scripts/v7/bench_panel_oracle.mjs",
                                 js.relative_to(root).as_posix()), encoding="utf-8")
    runpy.run_path(str(py), run_name="__main__")
```

```sh
python compare_upstream.py ../ash-upstream --rust target/release/ash_battle_batch.dll --output runs/r13-upstream.jsonl --threads 4 --repeats 12 --copies 1 --cpus 0 2 4 6 --workloads dense
```

Linux 使用 `target/release/libash_battle_batch.so`。根据机器的逻辑 CPU 编号调整 `--cpus`，记录处理器、运行时和线程数，方便对照。
