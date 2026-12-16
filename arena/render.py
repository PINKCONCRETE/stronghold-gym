"""Build the unranked decision lab and empty public board. No local run directories are read."""

import json
from pathlib import Path

from panel import START
from suites import BONDS, FROZEN, LEGACY_PINS, OFFICIAL
from tasks import capture

from ash_rl.competitive_rollout import pinned_competitive_mode

WEB = Path(__file__).parent / "web"


def write(tasks):
    _, rules, encoding = pinned_competitive_mode()
    data = dict(
        tasks=tasks,
        entries=[],
        rules=rules,
        encoding=encoding,
        legacyPins=LEGACY_PINS,
        start=START,
        frozen=FROZEN,
        official=OFFICIAL,
        bonds=BONDS,
    )
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with (WEB / "board.js").open("w", encoding="utf-8", newline="\n") as f:
        print("window.BENCH = " + text.replace("<", "\\u003c") + ";", file=f)


if __name__ == "__main__":
    write(capture())
