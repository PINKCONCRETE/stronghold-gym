# Third-Party Notices

`stronghold-gym` is licensed under the GNU General Public License v3.0 or later (see `LICENSE`).

1. **Stronghold-Protocol** (Pinned Submodules & Simulation Backend)
   - Source: https://github.com/sganggs/Stronghold-Protocol
   - Solo 20 uses [ca1fe23db016241a3b4d79bbec52c14f433d9a8b](https://github.com/PINKCONCRETE/Stronghold-Protocol/commit/ca1fe23db016241a3b4d79bbec52c14f433d9a8b) on the PINKCONCRETE fork.
   - Previous Solo 20 (RC3) uses 8772b8fc778f38d7cbeb5e588c0f8bd5d81d22d4.
   - Optional replay compatibility with the original scaling uses [f609299c537f34bae314fa17a6f78d92214b1a92](https://github.com/PINKCONCRETE/Stronghold-Protocol/commit/f609299c537f34bae314fa17a6f78d92214b1a92).
   - [PRTS](https://prts.wiki) is credited for the mechanics references in the [audit](docs/mechanics_diff_audit.md).
   - Alliance S01: f25db97670dc3562e12d36600449f99dc8d8e020 (PINKCONCRETE mirror)
   - License: GNU GPL-3.0-or-later

2. **Stronghold-RL** (Algorithmic & IPC Architecture Reference)
   - Source: https://github.com/Stardust-minus/Stronghold-RL
   - License: GNU GPL-3.0-or-later

3. **Gymnasium & PettingZoo**
   - Source: https://github.com/Farama-Foundation/Gymnasium and https://github.com/Farama-Foundation/PettingZoo
   - License: MIT License

4. **Pydantic**
   - Source: https://github.com/pydantic/pydantic
   - License: MIT License

5. **PyTorch**
   - Source: https://github.com/pytorch/pytorch
   - License: BSD-3-Clause License

## Research references

AutoTavern (MCG-NJU), SpireNet and SpireAdvisor (YuuLuo) publish their repository code under MIT. We studied their environment, evaluation, training and deployment designs. The Gym pilot uses its own implementation. The [research report](research/NEXT-STAGE-RESEARCH.md) links the reviewed revisions and upstream notices.

The Gym submodule points to the [PINKCONCRETE fork](https://github.com/PINKCONCRETE/Stronghold-Protocol/tree/sim/ash-v311-dec08) containing the audited Stronghold-Protocol rules used by the simulator.

## Native runtime

The Rust preparation tests and field comparisons use the GPL-3.0-or-later [Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol) simulation as an independent reference. The [reviewed revisions](crates/ash-sim/rules/) identify the season referee and a separate development checkout. Only the season referee is pinned as the four-player submodule. See the [native workflow](docs/native-workflow.md).

The native crates use [PyO3](https://github.com/PyO3/pyo3), [Rayon](https://github.com/rayon-rs/rayon), [Serde](https://github.com/serde-rs/serde) and [serde_json](https://github.com/serde-rs/json) under MIT or Apache-2.0. Optional [mimalloc](https://github.com/microsoft/mimalloc) is MIT licensed. Cargo.lock records their exact versions. The GPU path uses the locally installed PyTorch and NVIDIA runtime. No model weights, NVIDIA binaries, or generated rule tables ship in this source release.

## Game IP Notice

*Arknights* (《明日方舟》), its characters, mechanics data tables, and visual/audio assets are the intellectual property of Shanghai Hypergryph Network Technology Co., Ltd. (上海鹰角网络科技有限公司) and its global publishers. Official game data and assets are NOT distributed in this repository.
