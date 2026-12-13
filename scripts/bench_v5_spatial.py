"""Compare the same compact collider rows on captured R13/Boss coordinates."""

import argparse
import ctypes
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch


def gpu_tiles(points, offsets):
    x, y = points.unbind(1)
    tr, tc = y.round(), x.round()
    tile = torch.where((tr >= 0) & (tr < 19) & (tc >= 0) & (tc < 21), tr * 21 + tc, -1)
    low = (points - 0.1 + 0.5 + 1e-9).floor().clamp_min(0)
    high = (points + 0.1 - 0.5 - 1e-9).ceil()
    c = low[:, :1] + offsets[0]
    r = low[:, 1:] + offsets[1]
    dx = torch.maximum(c - 0.5 - x[:, None], x[:, None] - c - 0.5)
    dy = torch.maximum(r - 0.5 - y[:, None], y[:, None] - r - 0.5)
    inside = (c <= high[:, :1]) & (r <= high[:, 1:]) & (c < 21) & (r < 19)
    inside &= (dx <= 0) | (dy <= 0) | (dx.square() + dy.square() < 0.1 * 0.1)
    ids = torch.where(inside, r * 21 + c, 399).sort(dim=1).values
    return torch.cat((tile[:, None], torch.where(ids < 399, ids, -1)), dim=1).short()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("geometry", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("--repeats", type=int, default=9)
    args = p.parse_args()
    frames = [r["positions"] for r in json.loads(args.geometry.read_bytes())]
    library = ctypes.CDLL(str(args.library.resolve()))
    native = library.ash_collider_tiles
    native.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32)
    native.restype = ctypes.c_int32
    simd = library.ash_collider_tiles_simd
    simd.argtypes, simd.restype = native.argtypes, native.restype
    offsets = torch.tensor([[0, 1, 0, 1], [0, 0, 1, 1]], device="cuda")
    for count in (1, 16, 32, 64, 128, 256, 512, 1024):
        xy = np.concatenate([frames[i % len(frames)] for i in range(count)]).astype("float64")
        host = torch.from_numpy(xy)
        points = host.cuda()
        out = np.empty((len(xy), 5), dtype="int16")

        def cpu(kernel=native, xy=xy, out=out):
            if kernel(xy.ctypes.data, out.ctypes.data, len(xy)):
                raise RuntimeError("Invalid native batch")
            return out

        reference = cpu().copy()
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            gpu_tiles(points, offsets)
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(graph):
            result = gpu_tiles(points, offsets)

        def transfer(points=points, host=host, graph=graph, result=result):
            points.copy_(host)
            graph.replay()
            return result.cpu().numpy()

        def resident(graph=graph):
            graph.replay()
            torch.cuda.synchronize()

        for rep in range(args.repeats + 1):
            methods = [
                ("rust", cpu),
                ("rust_simd", lambda: cpu(simd)),
                ("gpu_roundtrip", transfer),
                ("gpu_resident", resident),
            ]
            for name, fn in methods[rep % 4 :] + methods[: rep % 4]:
                begin = perf_counter_ns()
                actual = fn()
                micros = (perf_counter_ns() - begin) / 1000
                if actual is None:
                    actual = result.cpu().numpy()
                np.testing.assert_array_equal(actual, reference)
                if rep:
                    print(
                        json.dumps(
                            dict(
                                frames=count,
                                entities=len(xy),
                                method=name,
                                rep=rep,
                                us=micros,
                                verified=True,
                                capture_frames=len(frames),
                            )
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
