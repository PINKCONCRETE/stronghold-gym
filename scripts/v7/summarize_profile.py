"""Aggregate exclusive scope samples and requested heap bytes across the four full fields."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path


def summarize(path, node):
    rows = json.loads(gzip.decompress(path.read_bytes()))["cases"]
    times = Counter()
    paths = defaultdict(Counter)
    allocs, sizes = Counter(), Counter()
    print(path)
    for case, values in rows.items():
        if node:
            stacks = values["cpu"]["stackMicros"]
            factor = 1e-6
            for stack, size in values["heap"]["estimatedBytes"].items():
                sizes[stack.rsplit(";", 1)[-1]] += size
        else:
            stacks = values["sample"]["stacks"]
            factor = values["sample"]["totalNs"] * 1e-9 / sum(stacks.values())
            for name, (calls, size) in values["alloc"]["heap"].items():
                allocs[name] += calls
                sizes[name] += size
        for stack, weight in stacks.items():
            name = stack.rsplit(";", 1)[-1]
            times[name] += weight * factor
            paths[name][stack] += weight * factor
        print(
            case,
            "samples/weights",
            sum(stacks.values()),
            "ordinary",
            values["timed"]
            if node
            else (values["warmup"]["importNs"], values["warmup"]["totalNs"]),
        )
    print("top exclusive functions, percentage of sampled time, dominant observed stack")
    for name, weight in times.most_common(10):
        print(name, round(100 * weight / times.total(), 2), paths[name].most_common(1)[0][0])
    print("allocated totals", allocs.total(), sizes.total())
    for name, size in sizes.most_common(10):
        print(name, allocs[name], size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    for file in parser.parse_args().files:
        summarize(file, "node" in file.name)
