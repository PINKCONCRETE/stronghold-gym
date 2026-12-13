"""Experimental fixed-tick CUDA backend for the four oracle-verified native field scenarios."""

from __future__ import annotations

import ctypes
import hashlib
import json
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, TypeAlias

import torch
from torch.cuda import _utils as cu


def compile_field(source: str, names: tuple[str, ...] = ("battle",)) -> dict[str, cu._CudaKernel]:
    # NVRTC ships in the torch wheel. This translation unit only uses CUDA builtins.
    nvrtc = cu._get_gpu_rtc_library()
    program = ctypes.c_void_p()
    status = nvrtc.nvrtcCreateProgram(
        ctypes.byref(program), source.encode(), b"field.cu", 0, None, None
    )
    if status:
        raise RuntimeError(f"nvrtcCreateProgram returned {status}")
    major, minor = torch.cuda.get_device_capability()
    flags = [
        f"--gpu-architecture=compute_{major}{minor}".encode(),
        b"--fmad=false",
        b"--prec-div=true",
        b"--prec-sqrt=true",
        b"--std=c++17",
    ]
    try:
        status = nvrtc.nvrtcCompileProgram(
            program, len(flags), (ctypes.c_char_p * len(flags))(*flags)
        )
        size = ctypes.c_size_t()
        if status:
            nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value)
            nvrtc.nvrtcGetProgramLog(program, log)
            raise RuntimeError(log.value.decode())
        if nvrtc.nvrtcGetPTXSize(program, ctypes.byref(size)):
            raise RuntimeError("NVRTC failed to size the compiled field")
        ptx = ctypes.create_string_buffer(size.value)
        if nvrtc.nvrtcGetPTX(program, ptx):
            raise RuntimeError("NVRTC failed to return the compiled field")
        kernels = cu._cuda_load_module(ptx.raw, list(names))
        if not isinstance(kernels, dict):
            raise RuntimeError("NVRTC module is missing its kernel table")
        return kernels
    finally:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(program))


def initializer(v: object) -> str:
    if isinstance(v, list):
        return "{" + ",".join(initializer(x) for x in v) + "}"
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, float):
        return v.hex()
    return str(v)


def source_for(case: dict[str, Any]) -> str:
    y = case["yak"]
    s = y["stats"]
    spawns = case["spawns"]
    constants = dict(
        N=len(spawns),
        PATH_COUNT=len(case["path"]),
        AIR_COUNT=len(case["air_path"]),
        OP_X=8,
        OP_Y=9,
        START_X=case["start"][1],
        START_Y=case["start"][0],
        OP_HP=s["maxHp"],
        OP_ATK=s["atk"],
        OP_DEF=s["def"],
        OP_BLOCK=s["blockCnt"],
        OP_INTERVAL=s["bat"] * 100 / s["aspd"],
        HP_PCT=y["hp_pct"],
        DEF_PCT=y["def_pct"],
        COST=y["cost"],
        DURATION=y["duration"],
        RECOVERY=y["recovery"],
        SPEED_MUL=case["speed_mul"],
        DP_INIT=case["dp_init"],
        DP_RATE=case["dp_rate"],
        DP_MAX=case["dp_max"],
        LIMIT=case["limit"],
        FIELD_SEED=case["seed"],
    )
    lines = [f"constexpr auto {k} = {initializer(v)};" for k, v in constants.items()]
    lines.append(
        "struct EnemyDef { double hp, atk, defense, speed, interval, wind, rest; "
        "int weight; bool flying; };"
    )
    defs = []
    for enemy in case["enemies"]:
        stats = enemy["stats"]
        defs.append(
            [
                stats["maxHp"],
                stats["atk"],
                stats["def"],
                stats["moveSpeed"],
                stats["bat"] * 100 / stats["aspd"],
                enemy["wind"],
                enemy["rest"],
                stats["blockCnt"],
                enemy["flying"],
            ]
        )
    tables = {
        "EnemyDef DEFS[]": defs,
        "int PATH[][2]": case["path"],
        "int AIR[][2]": case["air_path"] or [[0, 0]],
        "double SUFFIX[]": case["suffix"],
        "bool SPEED_TILES[][11]": case["speed_tiles"],
        "double TIMES[]": [s["time"] for s in spawns],
        "int KINDS[]": [s["kind"] for s in spawns],
    }
    lines.extend(
        f"__device__ __constant__ {key} = {initializer(value)};" for key, value in tables.items()
    )
    lines.append(Path(__file__).with_name("v6_battle.cu").read_text(encoding="utf8"))
    return "\n".join(lines)


@lru_cache(maxsize=16)
def _resident_kernels(source: str, device_index: int) -> dict[str, cu._CudaKernel]:
    with torch.cuda.device(device_index):
        return compile_field(source, ("advance", "field_layout"))


FieldOrder: TypeAlias = tuple[tuple[int, int], ...]
Signature: TypeAlias = tuple[FieldOrder, tuple[tuple[str, int], ...], torch.device]


@dataclass(frozen=True)
class FieldSnapshot:
    signature: Signature
    blocks: tuple[tuple[torch.Tensor, torch.Tensor], ...]


class CudaFieldBatch:
    """Resident independent fields, grouped by immutable inputs in caller order.

    Each checkpoint belongs to an ordered scenario list and device. The checkpoint
    can be loaded by a separately constructed compatible batch on that same device.
    Run operations on one CUDA stream, or synchronize across streams at handoff.
    """

    def __init__(
        self,
        binary: Path,
        scenarios: list[tuple[int, int]],
        device: str | torch.device | None = None,
    ) -> None:
        if not scenarios:
            raise ValueError("expected at least one verified field")
        keys = tuple(scenarios)
        groups: dict[tuple[int, int], list[int]] = {}
        for i, case in enumerate(keys):
            if case not in ((1, 67), (1, 603), (2, 43), (3, 362)):
                raise ValueError(f"unsupported CUDA field {case}")
            groups.setdefault(case, []).append(i)
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if device is None
            else torch.device(device)
        )
        if self.device.type != "cuda":
            raise ValueError("CUDA device required")
        self.groups: list[tuple[cu._CudaKernel, torch.Tensor, torch.Tensor]] = []
        signatures = []
        order = []
        with torch.cuda.device(self.device):
            for (rd, seed), inds in groups.items():
                case_data = json.loads(
                    subprocess.check_output([str(binary.resolve()), "case", str(rd), str(seed)])
                )
                src = source_for(case_data)
                kernels = _resident_kernels(src, torch.cuda.current_device())
                layout = torch.empty(1, dtype=torch.int32, device=self.device)
                kernels["field_layout"](args=[layout])
                width = int(layout.item())
                states = torch.empty((len(inds), width), dtype=torch.uint8, device=self.device)
                rows = torch.empty((len(inds), 4), dtype=torch.int32, device=self.device)
                self.groups.append((kernels["advance"], states, rows))
                signatures.append((hashlib.sha256(src.encode()).hexdigest(), width))
                order.extend(inds)
            self.restore_order = torch.tensor(
                sorted(range(len(order)), key=order.__getitem__),
                dtype=torch.long,
                device=self.device,
            )
        self.signature = (keys, tuple(signatures), self.restore_order.device)
        self.reset()

    def _advance(self, ticks: int, reset: bool = False) -> None:
        with torch.cuda.device(self.device):
            for kernel, states, rows in self.groups:
                kernel(
                    grid=((len(rows) + 31) // 32, 1, 1),
                    block=(32, 1, 1),
                    args=[states, rows, len(rows), ticks, int(reset)],
                )

    def reset(self) -> None:
        self._advance(0, reset=True)

    def batch_step(self, ticks: int) -> None:
        if not isinstance(ticks, int) or not 0 <= ticks <= 2**31 - 1:
            raise ValueError("ticks must fit a nonnegative int32")
        self._advance(ticks)

    def batch_rollout(self) -> None:
        self._advance(-1)

    def results(self) -> bytes:
        rows = [row for _, _, row in self.groups]
        ordered = rows[0] if len(rows) == 1 else torch.cat(rows).index_select(0, self.restore_order)
        return bytes(ordered.cpu().numpy().tobytes())

    def save_state(self) -> FieldSnapshot:
        return FieldSnapshot(
            self.signature, tuple((s.clone(), r.clone()) for _, s, r in self.groups)
        )

    def load_state(self, snapshot: FieldSnapshot) -> None:
        if not isinstance(snapshot, FieldSnapshot) or snapshot.signature != self.signature:
            raise ValueError("snapshot requires the same field order, kernel layout and device")
        # Validate all buffers before committing any row.
        for (_, s, r), (ss, rr) in zip(self.groups, snapshot.blocks, strict=True):
            for a, b in ((s, ss), (r, rr)):
                if (a.shape, a.dtype, a.device) != (b.shape, b.dtype, b.device):
                    raise ValueError("incompatible CUDA field buffer")
        for (_, s, r), (ss, rr) in zip(self.groups, snapshot.blocks, strict=True):
            s.copy_(ss)
            r.copy_(rr)

    def fork_state(self) -> CudaFieldBatch:
        branch = object.__new__(type(self))
        branch.device = self.device
        branch.signature = self.signature
        branch.restore_order = self.restore_order
        branch.groups = [(k, s.clone(), r.clone()) for k, s, r in self.groups]
        return branch
