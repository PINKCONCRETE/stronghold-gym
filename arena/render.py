"""Reproduce the static leaderboard with independent engine replays, no checkpoints."""

import hashlib
import json
from pathlib import Path

from panel import GAMES, START
from tasks import capture
from verify import check, verify

WEB = Path(__file__).parent / "web"
ENTRIES = {
    "scan": ("顺序落位", "规则策略", "取第一个合法空格，统一朝右。"),
    "center": ("中线部署", "规则策略", "优先中线空格，按单位类型分前后排，统一朝右。"),
    "tiny": ("Tiny PPO", "单次更新", "单席 CPU 训练 1 局，做 1 次更新。用于验证训练流程。"),
}


def assemble(tasks, reports):
    rules = reports["scan"]["rules"]
    encoding = reports["scan"]["encoding"]
    entries = []
    for key, (name, kind, note) in ENTRIES.items():
        report = reports[key]
        raw = (WEB / "results" / f"{key}.jsonl").read_bytes().replace(b"\r\n", b"\n")
        check(hashlib.sha256(raw).hexdigest() == report["sha256"], "Replay file changed")
        check(report["rules"] == rules and report["encoding"] == encoding, "Mixed versions")
        check(
            [g["seed"] for g in report["games"]] == list(range(START, START + GAMES)),
            "Partial or misordered panel",
        )
        entries.append(
            dict(
                id=key,
                name=name,
                kind=kind,
                note=note,
                sha256=report["sha256"],
                games=report["games"],
            )
        )
    return dict(
        start=START, size=GAMES, rules=rules, encoding=encoding, tasks=tasks, entries=entries
    )


def write(data):
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with (WEB / "board.js").open("w", encoding="utf-8", newline="\n") as f:
        print("window.BENCH = " + text.replace("<", "\\u003c") + ";", file=f)


if __name__ == "__main__":
    results = {key: verify(WEB / "results" / f"{key}.jsonl") for key in ENTRIES}
    write(assemble(capture(), results))
