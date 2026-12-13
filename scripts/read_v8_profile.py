"""Export a time-weighted V8 call tree and leaf timings from a CPU profile."""

import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    profile = json.loads(args.profile.read_bytes())
    args.out.mkdir(parents=True, exist_ok=True)
    for node in profile["nodes"]:
        frame = node["callFrame"]
        url = frame["url"].replace("\\", "/")
        if "/stronghold-gym/" in url:
            frame["url"] = url.split("/stronghold-gym/")[-1]
    with gzip.open(args.out / "r13.cpuprofile.gz", "wt", encoding="utf8") as f:
        json.dump(profile, f, separators=(",", ":"))
    nodes = {n["id"]: n for n in profile["nodes"]}
    parents = {child: n["id"] for n in nodes.values() for child in n.get("children", [])}
    own = Counter()
    total = Counter()
    for leaf, us in zip(profile["samples"], profile["timeDeltas"], strict=True):
        own[leaf] += us
        while leaf is not None:
            total[leaf] += us
            leaf = parents.get(leaf)
    rows = Counter()
    for i, us in own.items():
        f = nodes[i]["callFrame"]
        rows[(f["url"], f["lineNumber"] + 1, f["functionName"])] += us
    with (args.out / "r13-self.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["module", "line", "function", "sample_us"])
        writer.writerows((*key, us) for key, us in rows.most_common())
    (root,) = [i for i in nodes if i not in parents]
    width, row_height = 1280, 16
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width=str(width))
    max_depth = 0

    def draw(i, x, depth):
        nonlocal max_depth
        size = width * total[i] / total[root]
        if size < 0.6:
            return
        max_depth = max(depth, max_depth)
        frame = nodes[i]["callFrame"]
        name = frame["functionName"] or "(anonymous)"
        g = ET.SubElement(svg, "g")
        ET.SubElement(
            g, "title"
        ).text = f"{name} {frame['url']}:{frame['lineNumber'] + 1} {total[i] / 1000:.1f} ms"
        color = f"hsl({19 + (sum(map(ord, name)) % 34)},80%,69%)"
        ET.SubElement(
            g,
            "rect",
            x=f"{x:.2f}",
            y=str(depth * row_height),
            width=f"{size:.2f}",
            height="15",
            fill=color,
        )
        if size > 36:
            ET.SubElement(
                g,
                "text",
                x=f"{x + 2:.2f}",
                y=str(depth * row_height + 11),
                style="font:10px monospace",
            ).text = name[: int((size - 4) / 6.2)]
        for child in nodes[i].get("children", []):
            draw(child, x, depth + 1)
            x += width * total[child] / total[root]

    draw(root, 0, 0)
    svg.set("height", str((max_depth + 1) * row_height))
    ET.ElementTree(svg).write(args.out / "r13-flame.svg", encoding="utf8")


if __name__ == "__main__":
    main()
