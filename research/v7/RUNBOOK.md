# V7.5 构建和复验

在 `stronghold-gym` 根目录运行，使用已装好项目依赖、PyTorch、Node 和 Rust 工具链的环境。保留 `third_party/stronghold-protocol` 的 `f25db976` 规则版本。下面的命令把新测量写入 `runs` 或 `target`，可为每次实验选择不同的子目录。[公开样例](raw/v75/)包含复验开局和评测摘要，模型及本机运行日志另行保留。

需要读取或限定 CPU 亲和性的基准使用 `psutil`。它不在项目的常规依赖中，缺少时用 `uv pip install --python .venv/bin/python psutil` 安装。Windows 的解释器路径为 `.venv\Scripts\python.exe`。本文使用 `--no-sync` 保留当前环境的 CUDA 版 PyTorch 和本机扩展。

## 构建

从[快速开始](../../README.md#快速开始)获取子模块并安装依赖。Cargo 通过 Node 从锁定的子模块生成两张索引表，写入本机目标目录。常规构建使用稳定 Rust 和系统分配器，无需本机指令集或 CUDA。已有 uv 和 Cargo 缓存时可给安装脚本加 `--offline`，程序会在当前虚拟环境重装扩展并检查接口。

```sh
uv run --no-sync python scripts/v7/install_native.py
cargo build --locked --release -p ash-sim --bin ash-field
```

### Linux 本机采样优化

在实际运行的主机上编译。下面使用当前工具链的 LLVM 工具与 profiling runtime，示例开启 mimalloc，需要 C 编译器。也可省略 `--mimalloc`。需要跨不同 CPU 分发时省略 `--native-cpu`。先确认本机的运行库和工具可用，再执行构建。

```sh
rustup component add llvm-tools
uv run --no-sync python scripts/v7/build_pgo.py --output runs/v75-local/pgo --native-cpu --mimalloc
uv run --no-sync python scripts/v7/install_native.py --pgo runs/v75-local/pgo
```

[构建脚本](../../scripts/v7/build_pgo.py) 先插桩运行两个 R13 场地各两次，再从种子 97330 开始走四次选牌、经营、普通战斗与跨轮。合并本轮生成的计数，重新编译后再次核对结算与 R2 观测。目录含扩展、`ash-field`、`panel.profdata` 和工具链及 SHA-256 清单 `build.json`。安装脚本检查编译器版本、Rust 源文件和六张内嵌规则表的合并摘要、编译选项与采样数据摘要。更换源码、规则表或 CPU 时重新采样。构建脚本的 `--target-dir` 如果改过，安装时使用同一目录以复用编译缓存。

### Windows GNU 复现

当前主机为 `x86_64-pc-windows-gnu`。如果工具链缺少 profiler 运行库，[准备脚本](../../scripts/v7/prepare_windows_pgo.py) 可按已安装 rustup 清单的 SHA-256 核对匹配版本的官方工具、源码和运行库。脚本在独立目录生成本机所需文件并跑一次插桩验证。首次下载时显式添加 `--download`，有缓存后可以离线运行。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py scripts/v7/prepare_windows_pgo.py --output target/v75-llvm --cache runs/v75 --download
```

在 Windows 上运行整个工作区的 Rust 测试时，PyO3 测试程序需要在当前会话中找到 Python DLL。

```powershell
$pythonHome = & $py -c "import sys; print(sys.base_prefix)"
$env:PATH = "$pythonHome;$env:PATH"
$env:PYO3_PYTHON = (Resolve-Path $py).Path
cargo test --workspace --locked
```

本机没有独立的 MinGW C 编译器，因此选用项目内的 Zig 0.14.1 编译 mimalloc。已有可用的目标 C 工具链可以跳过这段。变量只设置在当前 PowerShell 会话中。

```powershell
uv pip install --target runs/v75/zig --no-deps ziglang==0.14.1
$env:ZIG_GLOBAL_CACHE_DIR = (New-Item -Type Directory -Force runs/v75/zig-cache).FullName
$env:ZIG_LOCAL_CACHE_DIR = (New-Item -Type Directory -Force runs/v75/zig-local).FullName
$env:PATH = (Resolve-Path runs/v75/zig/ziglang).Path + ";" + $env:PATH
$env:CC_x86_64_pc_windows_gnu = "zig cc -target x86_64-windows-gnu"
$env:AR_x86_64_pc_windows_gnu = (Resolve-Path target/v75-llvm/llvm-ar.exe).Path
$env:CRATE_CC_NO_DEFAULTS = "1"
$env:CFLAGS_x86_64_pc_windows_gnu = "-O3 -ffunction-sections -fdata-sections -Wno-date-time"
$env:SOURCE_DATE_EPOCH = "0"
```

```powershell
& $py scripts/v7/build_pgo.py --output runs/v75-local/pgo --llvm-bin target/v75-llvm --target-dir target/v75-pgo --native-cpu --mimalloc --jobs 5
& $py scripts/v7/install_native.py --pgo runs/v75-local/pgo --target-dir target/v75-pgo
```

## 战斗与开局

Linux 示例使用构建目录内的文件，Windows 将 `.so` 换为 `.pyd`，将 `ash-field` 换为 `ash-field.exe`。CPU 编号以本机可用的亲和性为准。完整帧验证需要充足的临时磁盘空间，可以逐场运行。不要给帧验证添加 `--receipt-only`。

```sh
pgo=runs/v75-local/pgo
export ASH_FIELD_TEST_BINARY="$PWD/$pgo/ash-field"
for field in r13-from-zero r13-normal r13-unseen r13-variant
do
    uv run --no-sync python scripts/v7/check_raw_field.py "research/v7/raw/v72/$field" --bin "$ASH_FIELD_TEST_BINARY" || exit 1
done
uv run --no-sync python scripts/v7/bench_panel.py --raw --rust "$pgo/ash_battle_batch.so" --workloads panel dense --threads 1 4 --cpus 0 2 4 6 --repeats 5 --output runs/v75-local/node.jsonl
uv run --no-sync python scripts/v7/bench_panel.py --raw --without-node --holdout --rust "$pgo/ash_battle_batch.so" --workloads opening panel --opening-copies 8 --copies 2 --threads 1 4 --cpus 0 2 4 6 --repeats 8 --output runs/v75-local/holdout.jsonl
uv run --no-sync python scripts/v7/audit_native_openings.py --replay research/v7/raw/v75/audit-grid.json.gz --output runs/v75-local/grid.json.gz
uv run --no-sync python scripts/v7/audit_native_openings.py --replay research/v7/raw/v75/audit-1024.json.gz --output runs/v75-local/large.json.gz
uv run --no-sync python scripts/v7/bench_native_openings.py --openings research/v7/raw/v75/audit-1024.json.gz --rust "$pgo/ash_battle_batch.so" --threads 1 4 16 --envs 64 --horizon 23 --repeats 21 --output runs/v75-local/prep.jsonl
ASH_PREP_ORACLE=1 uv run --no-sync python -m pytest tests/test_v74_native_prep.py -k advertised
```

比较多个构建时，分别放入名称不同的目录，向同一个 `bench_panel.py` 命令重复传 `--rust`。对比不同实现时使用独立的 Cargo 构建目录并加 `--require-distinct`，避免两个路径因缓存命中而指向相同的二进制。核对打包前后是否一致时省略这个选项。开局需要加 `--without-node --raw`。单独测 Rust 开局、混合与高密度可用 `--workloads opening panel dense --opening-copies 6 --repeats 10`。

`bench_panel.py --workloads opening` 测 R1 战斗。`bench_native_openings.py` 使用同一份动作带测 CPU 经营，分别记录重置、策略选择和准备阶段。可以重复传入 `--rust`，目录名和二进制摘要均须不同。计时包含 Python 与 PyO3 调用，逐帧观测散列在计时外计算。窗口须在选定种子的首场战斗前结束。

有两份支持同一批开局动作的扩展时，可以逐步比较快照、观测、结算输出和未支持动作的错误。脚本对每份面板的前 32 个种子额外检查不同摆放位置，并验证失败后快照不变。将 `reference` 指向较早的独立构建。同一份二进制不能作为两侧输入。此项用来防止同一规则实现内部出现回归，仍须另跑上方的 Node 对照。

```sh
reference=runs/v75-local/reference
uv run --no-sync python scripts/v7/check_opening_states.py --reference "$reference/ash_battle_batch.so" --candidate "$pgo/ash_battle_batch.so" --openings research/v7/raw/v75/audit-grid.json.gz research/v7/raw/v75/audit-1024.json.gz --branch-seeds 32 --output runs/v75-local/states.jsonl
```

`--copies` 可以同时传入多个正整数，按轮交替执行各个批量。每个面板包含四场 R13，下面依次测 20、40、80、160 场，保留各批的 `fields` 和 `seconds`。开局单独指定 `--opening-copies` 时只测指定值。请按分配到的 CPU 编号调整亲和性，先测批量，再固定批量测线程。可以用命令里的 `--threads 12 14 16 18 20 24 --copies 20` 组合测每批 80 场。

```sh
uv run --no-sync python scripts/v7/bench_panel.py --raw --without-node --rust "$pgo/ash_battle_batch.so" --workloads panel dense --threads 20 --copies 5 10 20 40 --cpus 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 --repeats 8 --output runs/v75-local/batches.jsonl
```

## CUDA 推理

下列命令使用已安装的本机扩展，权重路径指向本机的 Small BC 文件。基准会核对 SHA-256。请在可独占的一张 GPU 上运行。多卡环境中先确认可见设备映射并遵守机器的资源分配。不要将 Windows 本机二进制拷到 Linux 使用。

```sh
weights=runs/v4-local2/model/v4_bc_best.pt
grid=research/v7/raw/v75/audit-grid.json.gz
large=research/v7/raw/v75/audit-1024.json.gz
out=runs/v75-local
uv run --no-sync python scripts/v7/check_pipeline_actions.py --checkpoint "$weights" --openings "$grid" --group 64 --token-limits 72 --draft-limit 128 --check-fused --output "$out/policy.jsonl"
uv run --no-sync python scripts/v7/bench_native_pipeline.py --checkpoint "$weights" --openings "$grid" --precision fp32 --compact --token-limit 72 --draft-limit 128 --group 64 --repeats 6 --output "$out/fp32.jsonl"
uv run --no-sync python scripts/v7/bench_native_pipeline.py --checkpoint "$weights" --openings "$grid" --precision fp16 --compact --token-limit 72 --draft-limit 128 --group 64 --compare-fused --include-full --repeats 8 --output "$out/mixed.jsonl"
uv run --no-sync python scripts/v7/bench_native_pipeline.py --checkpoint "$weights" --precision fp16 --compact --token-limit 72 --draft-limit 128 --group 64 --compare-fused --include-full --repeats 8 --output "$out/r2-97330.jsonl"
uv run --no-sync python scripts/v7/bench_native_pipeline.py --checkpoint "$weights" --openings "$large" --r2-seed 200779 --precision fp16 --compact --token-limit 72 --draft-limit 128 --group 64 --compare-fused --include-full --repeats 8 --output "$out/r2-200779.jsonl"
uv run --no-sync python scripts/v7/bench_native_pipeline.py --checkpoint "$weights" --openings "$large" --envs 256 --horizon 23 --precision fp16 --compact --token-limit 72 --draft-limit 128 --groups 32 64 128 256 --fused-cuda --repeats 6 --output "$out/groups.jsonl"
uv run --no-sync python scripts/v7/bench_native_pipeline.py --checkpoint "$weights" --openings "$large" --envs 1024 --horizon 23 --precision fp16 --compact --token-limit 72 --draft-limit 128 --group 64 --compare-handoff --fused-cuda --repeats 8 --output "$out/handoff-large.jsonl"
uv run --no-sync python scripts/v7/bench_native_pipeline.py --checkpoint "$weights" --openings "$large" --envs 1024 --horizon 23 --precision fp16 --compact --token-limit 72 --draft-limit 128 --group 64 --compare-overlap --fused-cuda --repeats 8 --output "$out/overlap-large.jsonl"
uv run --no-sync python scripts/v7/bench_native_pipeline.py --checkpoint "$weights" --openings "$large" --envs 1024 --horizon 23 --precision fp16 --compact --token-limit 72 --draft-limit 128 --group 64 --compare-draft --fused-cuda --repeats 8 --output "$out/shared-draft.jsonl"
uv run --no-sync python scripts/v7/bench_native_pipeline.py --checkpoint "$weights" --openings "$large" --envs 768 --horizon 23 --precision fp16 --compact --token-limit 72 --draft-limit 128 --groups 32 48 64 96 128 192 --overlap-groups --coalesce-drafts --fused-cuda --repeats 12 --output "$out/groups-draft.jsonl"
uv run --no-sync python scripts/v7/bench_native_pool.py --batches 32 128 --compare-handoff --threads 16 --repeats 10 --output "$out/handoff-cpu.jsonl"
```

融合选项限于 CUDA 上的 192 维稠密、冻结 FP16 确定性推理。它从 FP32 推理模型复制权重，要求 PyTorch 提供 `torch.cuda._compile_kernel` 和可用的 NVIDIA NVRTC。Windows 使用独立编译子进程，优先按绝对路径加载 PyTorch 自带的 NVRTC 和配套的 builtins。无法定位唯一的库或加载失败时，改用 PyTorch 的编译入口。无须修改系统 PATH。换 PyTorch、驱动或 GPU 后先跑 `--check-fused`，逐个返回值与同形状 FP16 比较。若缺少 NVRTC 或发生差异，省去 `--check-fused`、`--compare-fused --include-full`、`--fused-cuda`，可继续跑常规推理与核对。默认精度为 FP32。组大小会影响数值，比较动作时应使用同样大小的组。

`--compare-overlap` 在相同的原生经营池上对照两种调度，逐次核对动作和三项分数摘要。程序中可显式调用 `run_window(vector, sampler, initial, horizon, overlap_preparation=True)`。仅用于确定性采样且必须传入 `native_prep_pool`。所有组按步交错提交，单个后台线程推进已经返回动作的组。下次使用该组前等候新观测。`environment_wait_s` 记录等待期间的时间，最后一批另记入 `drain_s`。

`--compare-draft` 在重叠推进下只切换 `run_window(..., coalesce_drafts=True)`。需要确定性采样、`--compact` 和原生经营池。按步合并完整观测相同的选牌行，保持原来的图宽，最后一批复制末行补足。仍按真实环境数计决策吞吐，`draft_unique` 给出各步不同观测数，`evaluated_rows` 包括填充行。遇到非选牌、索引溢出或省不下一整批时，本窗口剩余步骤沿用原调度。不会在随机采样或不同步骤间复用结果。

`--groups` 扫描多个能整除环境数的批量。`--overlap-groups` 开启重叠，`--coalesce-drafts` 允许上述共享。单一批量的动作和分数摘要必须在预热和计时期间保持一致，各批量分别重放到冻结 Node。批量改变时不强求浮点结果一致。

## 整局评测和优化器

```sh
uv run --no-sync python scripts/v7/bench_exact_rollout.py --checkpoint "$weights" --seats 4 --batch 2 --games 4 --parallel-batches 2 --repeats 3 --output "$out/full.jsonl"
uv run --no-sync python scripts/v7/bench_exact_rollout.py --checkpoint "$weights" --seats 4 --batch 2 --games 4 --parallel-batches 2 --compare-headless --repeats 4 --output "$out/full-headless.jsonl"
uv run --no-sync python scripts/v7/bench_exact_rollout.py --checkpoint "$weights" --seats 1 --batch 2 --games 4 --parallel-batches 2 --compare-headless --repeats 3 --output "$out/bot-headless.jsonl"
uv run --no-sync python scripts/v7/bench_exact_rollout.py --checkpoint "$weights" --seats 4 --batch 2 --games 8 --parallel-batches 2 --compare-rolling --repeats 4 --output "$out/rolling.jsonl"
uv run --no-sync python scripts/v7/bench_exact_rollout.py --checkpoint "$weights" --seats 4 --batch 2 --games 4 --compare-fields --repeats 3 --output "$out/full-parallel.jsonl"
uv run --no-sync python scripts/v7/bench_exact_rollout.py --checkpoint "$weights" --seats 1 --batch 2 --games 4 --compare-fields --repeats 3 --output "$out/bot-parallel.jsonl"
uv run --no-sync python scripts/v7/bench_exact_rollout.py --checkpoint "$weights" --seats 4 --batch 2 --games 4 --compare-fields 4 --repeats 3 --output "$out/field-threads.jsonl"
uv run --no-sync python scripts/v7/bench_exact_rollout.py --checkpoint "$weights" --seats 4 --batch 2 --games 8 --parallel-batches 2 --compare-fields --repeats 3 --output "$out/eight-pairs.jsonl"
uv run --no-sync python scripts/v7/bench_exact_rollout.py --checkpoint "$weights" --seats 4 --batch 1 --games 8 --parallel-batches 4 --compare-fields --repeats 3 --output "$out/eight-singles.jsonl"
uv run --no-sync python scripts/v7/bench_exact_rollout.py --checkpoint "$weights" --seats 4 --batch 1 --games 8 --parallel-batches 4 --compare-fields --repeats 3 --cpus 0 1 2 3 4 5 6 7 8 9 10 11 --output "$out/affinity-smt-eight.jsonl"
uv run --no-sync python scripts/v7/bench_exact_rollout.py --checkpoint "$weights" --seats 4 --batch 1 --games 8 --parallel-batches 4 --compare-async-readback 2 --repeats 3 --cpus 0 1 2 3 4 5 6 7 8 9 10 11 --output "$out/async-eight.jsonl"
uv run --no-sync python scripts/v7/bench_exact_rollout.py --checkpoint "$weights" --seats 1 --batch 1 --games 4 --parallel-batches 4 --compare-fields --repeats 3 --output "$out/bot-singles.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --updates 3 --pairs 3 --output "$out/ppo-headless.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --updates 3 --pairs 4 --compare-readback --output "$out/ppo-readback.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --pairs 3 --compact --minibatch 64 --output "$out/ppo-compact.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --pairs 3 --compact --minibatch 64 --bf16 --output "$out/ppo-bf16.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --updates 3 --pairs 4 --compare-runtime --regular-kernels --cpus 0 2 4 6 8 10 --output "$out/v5-early.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --seed 97319 --games 2 --handover-checkpoint "$weights" --pairs 3 --cpus 0 2 4 6 8 10 --output "$out/r13-serial.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --seed 97319 --games 2 --handover-checkpoint "$weights" --compare-fields --pairs 4 --cpus 0 2 4 6 8 10 --output "$out/r13-parallel.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --seed 97319 --games 2 --env-workers 1 --handover-checkpoint "$weights" --compare-fields 4 --pairs 3 --cpus 0 2 4 6 8 10 --output "$out/r13-one-worker.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --seed 97319 --games 1 --updates 2 --handover-checkpoint "$weights" --compare-lookahead 2 --pairs 3 --cpus 0 2 4 6 8 10 --output "$out/r13-next.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --updates 3 --pairs 3 --compare-runtime --regular-kernels --bf16 --cpus 0 2 4 6 8 10 --output "$out/early-bf16.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --updates 3 --games 4 --pairs 3 --compare-sampling 2 --output "$out/ppo-groups.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --updates 3 --games 4 --pairs 3 --compare-sampling 1 --output "$out/ppo-singles.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --updates 3 --games 4 --pairs 3 --compare-sampling 2 --bf16 --output "$out/ppo-groups-bf16.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --updates 2 --games 7 --pairs 3 --env-workers 4 --compare-sampling 2 --output "$out/ppo-tail.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --updates 10 --pairs 2 --bf16 --compare-runtime --cpus 0 2 4 6 8 10 --output "$out/ppo-ten.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --updates 8 --minibatch 128 --bf16 --compare-fields 2 --compact-training --cpus 0 1 2 3 4 5 6 7 8 9 10 11 --pairs 3 --output "$out/ppo-fields-8.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --updates 20 --minibatch 128 --bf16 --compare-fields 2 --compact-training --cpus 0 1 2 3 4 5 6 7 8 9 10 11 --pairs 3 --output "$out/ppo-fields-20.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --games 4 --env-workers 4 --sample-batch-size 2 --updates 20 --minibatch 128 --bf16 --compare-fields 2 --compact-training --cpus 0 1 2 3 4 5 6 7 8 9 10 11 --pairs 3 --output "$out/ppo-fields-two.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --games 4 --env-workers 4 --sample-batch-size 1 --updates 20 --minibatch 128 --bf16 --compare-fields 2 --compact-training --cpus 0 1 2 3 4 5 6 7 8 9 10 11 --pairs 3 --output "$out/ppo-fields-one.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --games 4 --env-workers 4 --sample-batch-size 2 --updates 20 --minibatch 128 --bf16 --compare-actor-cache 2 --compact-training --cpus 0 1 2 3 4 5 6 7 8 9 10 11 --pairs 3 --output "$out/ppo-cache-2.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --games 4 --env-workers 4 --sample-batch-size 2 --updates 20 --minibatch 128 --bf16 --compare-actor-fusion 2 --compact-training --cpus 0 1 2 3 4 5 6 7 8 9 10 11 --pairs 3 --output "$out/ppo-fusion-2.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --games 4 --env-workers 4 --sample-batch-size 2 --updates 20 --minibatch 128 --bf16 --compare-async-readback 2 --compact-training --cpus 0 1 2 3 4 5 6 7 8 9 10 11 --pairs 3 --output "$out/ppo-async-2.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --games 4 --env-workers 4 --sample-batch-size 2 --updates 20 --minibatch 128 --bf16 --compare-fill 2 --compact-training --cpus 0 1 2 3 4 5 6 7 8 9 10 11 --pairs 3 --output "$out/ppo-fill-2.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --games 4 --env-workers 4 --sample-batch-size 2 --updates 20 --minibatch 128 --bf16 --compare-throughput 2 --compact-training --cpus 0 1 2 3 4 5 6 7 8 9 10 11 --pairs 3 --output "$out/ppo-throughput-2.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --games 4 --env-workers 2 --sample-batch-size 1 --updates 8 --minibatch 128 --bf16 --compare-throughput 2 --compact-training --cpus 0 1 2 3 4 5 6 7 8 9 10 11 --pairs 2 --output "$out/ppo-throughput-two-workers.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --games 4 --env-workers 2 --sample-batch-size 1 --updates 3 --minibatch 128 --compare-throughput 2 --compact-training --cpus 0 1 2 3 4 5 6 7 8 9 10 11 --pairs 1 --output "$out/ppo-throughput-fp32.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --games 4 --env-workers 4 --sample-batch-size 1 --updates 20 --minibatch 128 --bf16 --compare-actor-cache 2 --compact-training --cpus 0 1 2 3 4 5 6 7 8 9 10 11 --pairs 3 --output "$out/ppo-cache-1.jsonl"
uv run --no-sync python scripts/v7/bench_complete_ppo.py --games 4 --env-workers 4 --updates 20 --minibatch 128 --bf16 --compare-actor-cache 2 --compact-training --cpus 0 1 2 3 4 5 6 7 8 9 10 11 --pairs 3 --output "$out/ppo-cache-all.jsonl"
uv run --no-sync python scripts/bench_v4_learner.py --compare-compact-graph --preallocate-gather --games 4 --minibatch 128 --epochs 2 --repeats 4
```

`bench_exact_rollout.py` 用冻结 Node 跑完整对局并核对轨迹，在 `--seats 1` 时另外三席由 Bot 控制。正式的 `python -m ash_rl.competitive_eval` 可以选用 `--device cuda --exact-graph-inference --batch 2 --parallel-batches 2`。该命令仍要求带有正确编码指纹的评测检查点。只需复用进程时可单独传 `--reuse-workers`。并行后最多会同时驻留 `batch × parallel_batches` 个 Node 环境，应一并检查内存。进程复用和多批并行同时开启时，整批结束即分配下一批种子，每个种子仍归属于原来的推理批次。

`--cpus` 限制基准进程和新建子进程使用的逻辑 CPU，省略时沿用当前进程的设置。上例中 0–11 为本机的六个性能核及其超线程。先检查目标机器上的拓扑和允许使用的核，再选择编号。

`bench_complete_ppo.py` 通过正式的 PPO 入口，在临时目录中从相同的随机初始化开始，比较保留画面和略去画面两条路径。`--compare-readback` 对比独立回读与图内的合并回读。`--compact` 对比启用压缩前后的第一次更新。每一轮都核对轨迹、结算、优化器实际样本数与模型参数，完成后自动释放临时模型。正式评测和训练可显式加 `--omit-renderer`。使用这个选项的检查点会记录加载器指纹，续训保持原来的选项。

`--compact-training` 让两组同时启用 `--compact-tokens --cache-rollout --preallocate-gather`，用于固定训练路径后比较采集方式。它和仅对照压缩的 `--compact`、包含缓存切换的 `--compare-runtime` 互斥。上面的八次、二十次更新两组命令都用四局四席、批量 128、两轮更新。按运行总量计算吞吐时要保留首次更新，并另报扣除首次更新的速度。`--output` 使用新文件，以免覆盖原始记录。

在同一台主机复测历史面板时，`--compare-runtime` 会在复用进程和两种 CUDA 图的基础上，开启略去画面、采样回读、常驻观测和预分配缓冲。`--regular-kernels` 使用常规训练内核，仍核对动作带、终局和样本量，并报告参数差异。省略此参数时启用确定性训练，未压缩的两组参数必须逐项相同。示例 CPU 编号只适用于本机，请按实际分配情况调整。

传入 `--handover-checkpoint` 会检查冻结 Small BC 的 SHA-256，用该文件初始化独立的临时模型，从 R13 接管第一席，禁止回退 R1。两个基准脚本中的 `--compare-fields` 都会在略去画面的条件下比较每局一线程和两线程。改用 `--compare-fields 4` 比较两线程和四线程。

跨更新预取用 `--compare-lookahead 2` 或 `--compare-lookahead 4`，数字表示每局线程数。例中一次只更新一局，实验组加 `--lookahead-handover` 预先推进下一局的 Bot 前缀。计划内存时再留一组环境。确定性且不跨宽度的比较还会核对模型参数和 AdamW 状态。

正式评测或 PPO 使用 `--parallel-fields` 自动略去画面，每个活跃对局最多使用两个 Node 线程，`--parallel-fields 4` 最多四个。这两个选项仅支持纯 Node，不能和 `--match-library` 一起使用。记录中保留线程数、画面加载器和并行代码的指纹。计算内存预算时，把在途环境数乘以每局的线程数。本机 16 GB 内存，测试到四局各两线程或两局各四线程。四局并行时已出现可用内存低于 1 GiB 的情况。

本机四席采集基准可以先用 `--batch 1 --parallel-batches 4 --exact-graph-inference --parallel-fields`。若需复现原本每批两局的分数，则用 `--batch 2 --parallel-batches 2`。换批大小会改变浮点舍入，即使动作相同也要单独检查分数。每次正式评测都给 `--out` 一个空目录，并传入评测种子范围内的起始值。

正式入口默认单席对三个 Bot。以下两次运行使用同一个策略、相同批次划分和五个评测种子，用第五局覆盖补位。两次输出独立保存，核对候选回放。带历史配置的评测产物请保存在其他目录。

```sh
uv run --no-sync python -m ash_rl.competitive_eval "$weights" --games 5 --seed 2100000823 --batch 1 --replays --device cuda --out "$out/eval-reference"
uv run --no-sync python -m ash_rl.competitive_eval "$weights" --games 5 --seed 2100000823 --batch 1 --replays --device cuda --parallel-batches 4 --exact-graph-inference --parallel-fields 2 --out "$out/eval-overlap"
cmp "$out/eval-reference/candidate.jsonl" "$out/eval-overlap/candidate.jsonl"
```

PPO 的 `--sample-batch-size N` 让每 N 局独立推进。第 i 组使用本次更新的采样种子加 i，i 从零开始。组内仍按原顺序等待所有活跃对局，允许最后一组不足 N 局。限制在途局数时，`--env-workers` 至少为 N，而且在小于更新总局数时应为 N 的整数倍。不能同时使用 `--ready-first`。分组会改变原来的随机采样流，续训必须保持配置。省略该选项即可沿用原有采样方式。

`--compare-sampling N` 使用相同的分组和种子，比较只容纳一组与多组重叠的完整训练。确定性模式下逐项核对动作带、动作对数概率和两项价值估计的摘要、终局、样本量与模型参数。`--audit-tape` 原有的动作带摘要仍可和历史运行对照，新增 `scores_sha256` 单独记录分数。

要固定在途环境数和分组，在两侧同时传 `--sample-batch-size N`，用 `--compare-fields 2` 单独比较每局一线程与两线程。它与 `--compare-sampling` 互斥。分组属于续训配置，改变时须另开实验。

`--compare-actor-cache 2` 在两组都使用每局两个线程，只在实验组加 `--cache-bf16-actor`。要比较单线程用 `--compare-actor-cache 1`。训练入口需同时开启 `--bf16 --exact-graph-inference`。这一选项另占一份采样模型的显存，按轮刷新参数。续训保持开关一致。

`--compare-actor-fusion 2` 两组均启用预转 BF16 权重，实验组增加 `--fused-bf16-actor`。训练时同时开启 `--bf16 --exact-graph-inference --cache-bf16-actor`。只用于 NVIDIA SM 80 及以上、有 NVRTC 的 192 维稠密采样模型。融合编码器并跳过采样时用不到的熵，保留四次随机抽样和原训练反向图。续训也须保留相同配置。换机后先做配对核验，若轨迹、分数、权重或优化器有差异，保留预转权重并关闭融合选项。

训练和评测都可传 `--async-actor-readback`。采集线程把同一组的动作和分数复制到锁页内存，环境线程等该组传输完成后执行动作。各组按就绪顺序提交 GPU 工作，组内行序不变。训练需开启 `--exact-graph-inference --packed-actor-readback --sample-batch-size 2`，组大小可调。评测需开启 `--exact-graph-inference` 并设置 `--parallel-batches` 大于 1。单组活动时没有另一组可重叠，建议沿用同步回读。

两个基准的 `--compare-async-readback 2` 都将每局战场线程数固定为 2，仅改变等待位置。BF16 训练的这组对照还会同时启用预转和融合采样，可去掉 `--bf16` 复验 FP32。正式训练保存异步回读选项，若续训时更改该选项，配置核对会失败。

`--compare-fill 2` 固定异步回读、分组和每局两个战场线程，对照启用确定性算法和诊断填充，实验组只加 `--skip-uninitialized-fill`。正式训练需要 `--device cuda --deterministic-training`。在独立训练进程使用。此选项会关闭空张量的自动填充，直到训练入口退出。换模型、设备或自定义算子后，应先用保留填充的配置核实新分支没有读取未写入的数据，再重做逐项对照。

`--compare-throughput 2` 固定采样分组、训练批量、CUDA 图、优化器和 CPU 打乱顺序。实验组启用无渲染、每局两个普通战场线程、异步打包回读、指数抽样和跳过诊断填充。传入 `--bf16` 时，加上独立的预转采样副本以及采样图和训练图融合。两边使用临时目录。检查每次更新的观测动作带、分数、计数和最终模型与优化器摘要。新主机先用相同分组运行三对，再逐步增加活跃环境数。以每秒非强制决策和含进程启动的总耗时分别判断。

独立启用时，`--exponential-sampling` 需要 `--exact-graph-inference`。它在四个分类头上分别抽取指数随机数，保留原来的概率归一化与对数似然检查。不同版本的 PyTorch 可能使用不同的多项式抽样算法，换版本后重做动作和随机数序列对照。`--fused-bf16-training` 需要 `--bf16 --training-graph`、支持 BF16 的 NVIDIA GPU、NVRTC、PyTorch 的融合 RMSNorm 反向算子和宽度 192 的稠密模型。首批预热及尾批使用常规路径。两项均为可选参数，恢复训练时须与检查点配置一致。

最后一条命令用临时副本更新同一份完整轨迹，不写入模型。默认 FP32，另传 `--bf16` 可以测试 BF16。对比图捕获和压缩时，记录预热、计时、优化器实际样本数、参数偏差与 KL。正式 PPO 可以选择 `--training-graph --compact-tokens --cache-rollout --preallocate-gather`，保留 CPU 生成的原始小批次顺序。该组合需要 CUDA 和稠密模型。多次训练的模型质量与显存余量须另行验收。 开启 `--cache-rollout --compact-tokens` 会将压缩索引随观测一起放到显存。加 `--deterministic-training` 时 CUDA 压缩训练按整行索引嵌入。

## 本机小规模学习效果

[训练、留出种子与完整命令](LEARNING.md#本机复验) 使用独立目录保存 16 次更新、64 局训练、两份配对评测与原始动作带。评测以初始 BC 为固定基线。比较训练效果时使用相同对手、座位、种子和 FP32 推理设置。不要把吞吐基准里用于核对参数的临时权重用作晋级依据。

## 换机后优先验证

1. 在目标主机重新编译通用版和采样优化版，按可用 CPU 集合复测混合、留出和稠密场景。分别记录实际分配的物理和逻辑 CPU。
2. 对齐权重、规则和编码指纹，先验收固定动作与跨轮，再逐步增加并发环境。连续开局文件最多支持 1,024 个不同种子，首轮共同前缀为 23 步。记录包含 reset 的速度、等待和最后一批收尾时间。
3. 对正式评测按固定小批次逐步增加并行批次数。训练另测采集、更新、显存、每秒非强制决策和 KL 早停。通过单卡核对后再考虑多卡扩展。
